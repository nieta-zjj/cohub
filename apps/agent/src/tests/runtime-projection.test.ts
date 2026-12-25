import assert from "node:assert/strict";
import { test } from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { convertMessages } from "@earendil-works/pi-ai/api/google-shared";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";
import { contextToPiMessages, type RuntimeContext } from "@cohub/protocol";
import { normalizeAssistantTurn } from "../assistant-message-normalizer.js";
import { toLlmMessages } from "../runtime/llm-messages.js";
import { mergeFinalAssistantContentWithStreamOrder } from "../stream/assistant-stream-state.js";
import { SessionManager } from "../runtime/local-session-manager.js";
import { syncCloudContext } from "../runtime/cloud-context.js";

const history: RuntimeContext = { revision: "r", throughTurnId: "t", messages: [
  { id: "u", turnId: "t", role: "user", content: [{ type: "text", text: "request" }] },
  { id: "a", turnId: "t", role: "assistant", provider: "p", model: "m", stopReason: "error", errorMessage: "failed", usage: { input: 7, output: 3 }, meta: { nativeApi: "anthropic-messages", createdAt: "2026-09-16T00:00:00Z" }, content: [
    { type: "thinking", thinking: "reasoning", signature: "opaque" },
    { type: "tool_use", id: "tc", name: "read", input: { path: "a" } },
    { type: "tool_result", tool_use_id: "tc", content: "result", is_error: true },
  ] },
] };

test("Cloud DB projection survives file reload with native reasoning, tools and error state", async () => {
  const root = await mkdtemp(join(tmpdir(), "cloud-projection-"));
  try {
    const path = join(root, "session.jsonl");
    const manager = SessionManager.create(root, root); manager.newSession({ id: "s" }); manager.setSessionFile(path);
    assert(syncCloudContext(manager, history));
    await manager.close();
    const reopened = await SessionManager.open(path, root);
    const expected = contextToPiMessages(history.messages);
    assert.deepEqual(reopened.buildSessionContext().messages, expected);
    assert.equal(syncCloudContext(reopened, { ...history, revision: "new" }), false);
    assert.deepEqual(reopened.buildSessionContext().messages, expected);
    const assistant = expected[1];
    assert(assistant);
    assert.equal(assistant.api, "anthropic-messages"); assert.equal(assistant.errorMessage, "failed");
    assert.equal((assistant.usage as { input: number }).input, 7);
    await reopened.close();
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("Gemini replays signed parts in native order and keeps only visible text across sources", () => {
  const model = {
    id: "gemini-4-argon", api: "google-generative-ai" as const, provider: "google", credential: "platform",
    name: "Gemini", baseUrl: "", input: ["text" as const], reasoning: true, contextWindow: 8192, maxTokens: 512,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
  const calls = ["one", "two"].map((id) => ({ type: "toolCall", id, name: "read", arguments: {}, thoughtSignature: btoa(id) }));
  const content = mergeFinalAssistantContentWithStreamOrder([
    { type: "text", text: "hello", textSignature: btoa("text") }, { type: "text", text: " " },
    { type: "thinking", thinking: "", thinkingSignature: btoa("thought") },
    { type: "text", text: "", textSignature: btoa("empty") }, { type: "text", text: "world" }, ...calls,
  ], [{ type: "tool_use", id: "one", name: "read", input: {} }], true);
  const results = ["two", "one"].map((toolCallId) => ({ toolCallId, toolName: "read", content: "ok" }));
  const saved = normalizeAssistantTurn({ api: model.api, content }, results);
  const manager = SessionManager.create(process.cwd(), process.cwd());
  manager.newSession({});
  syncCloudContext(manager, { ...history, messages: [{
    id: "a", turnId: "t", role: "assistant", provider: model.provider, model: model.id, content: saved.content,
    meta: { nativeApi: model.api, credential: model.credential },
  }] });
  const project = (mode: "chat" | "agent") => normalizeContext({ messages: toLlmMessages(manager.buildSessionContext().messages, mode) });
  const chat = project("chat");
  assert.deepEqual(convertMessages(model, chat)[0]?.parts, [
    { text: "hello", thoughtSignature: btoa("text") }, { text: " " }, { text: "", thought: true, thoughtSignature: btoa("thought") },
    { text: "", thoughtSignature: btoa("empty") }, { text: "world" },
  ]);
  for (const target of [{ ...model, credential: "user" }, { ...model, api: "google-vertex" as const }, { ...model, id: "other" }]) {
    assert.deepEqual(convertMessages(target, chat)[0]?.parts, [{ text: "hello world" }]);
  }
  const [request, responses] = convertMessages(model, project("agent"));
  assert.deepEqual(request?.parts?.slice(-2).map((p) => p.thoughtSignature), [btoa("one"), btoa("two")]);
  assert.deepEqual(responses?.parts?.map((p) => p.functionResponse?.id), ["one", "two"]);
});

test("generation placeholders never advance the Cloud resume marker", () => {
  const manager = SessionManager.create("/tmp", "/tmp"); manager.newSession({ id: "test" });
  const context: RuntimeContext = { ...history, messages: [{ id: "g", turnId: "t", role: "assistant", content: [{ type: "text", text: "queued" }], meta: { generationTaskId: "g", messageKind: "generation_result", generationStatus: "queued" } }] };
  assert.throws(() => syncCloudContext(manager, context), /not settled/);
  assert.equal(manager.getCustomEntries("cohub.context").length, 0);
  assert.equal(manager.buildSessionContext().messages.length, 0);
});
