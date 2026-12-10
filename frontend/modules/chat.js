import { sessionStore } from "./session-store.js";
import { $, escapeHtml, shortId, toast } from "./ui.js";

let busy = false;
let latestRequestId = "";

function updateConversationLabels() {
  const conversationId = sessionStore.getConversationId();
  $("conversation-id").textContent = conversationId;
  $("conversation-short").textContent = `SESSION ${shortId(conversationId, 6).toUpperCase()}`;
  $("latest-request-id").textContent = latestRequestId || "Chưa có";
}

function appendMessage(role, text, extra = {}) {
  const messages = $("chat-messages");
  const row = document.createElement("div");
  row.className = `message-row ${role === "user" ? "user-row" : "assistant-row"}`;

  if (role === "assistant") {
    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.textContent = "R";
    row.append(avatar);
  }

  const content = document.createElement("div");
  content.className = "message-content";
  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.append(document.createTextNode(role === "user" ? "YOU" : "RETURN ASSISTANT"));
  const time = document.createElement("time");
  time.textContent = "VỪA XONG";
  meta.append(time);

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  bubble.textContent = text;
  content.append(meta, bubble);

  if (extra.tags?.length) {
    const tagRow = document.createElement("div");
    tagRow.className = "response-tags";
    for (const value of extra.tags) {
      const tag = document.createElement("span");
      tag.className = "response-tag";
      tag.textContent = value;
      tagRow.append(tag);
    }
    content.append(tagRow);
  }

  if (extra.returnRequestId) {
    const requestLink = document.createElement("button");
    requestLink.className = "request-link";
    requestLink.type = "button";
    requestLink.dataset.openAdmin = extra.returnRequestId;
    requestLink.textContent = `Mở request ${shortId(extra.returnRequestId)} trong bàn xử lý ↗`;
    content.append(requestLink);
  }

  row.append(content);
  messages.append(row);
  messages.scrollTop = messages.scrollHeight;
  return row;
}

function appendLoadingMessage() {
  const row = appendMessage("assistant", "Đang tra cứu và xử lý yêu cầu…");
  row.classList.add("loading-message");
  row.querySelector(".message-bubble").innerHTML = '<span class="typing-dots"><i></i><i></i><i></i></span><span class="sr-only">Đang xử lý</span>';
  return row;
}

function pickReturnRequestId(data) {
  for (const result of Object.values(data?.child_results || {})) {
    if (result?.data?.return_request_id) return result.data.return_request_id;
  }
  return null;
}

async function sendChatMessage(message, input, apiRequest) {
  if (busy) return;
  busy = true;
  $("send-button").disabled = true;
  input.disabled = true;
  appendMessage("user", message);
  const pending = appendLoadingMessage();

  try {
    const data = await apiRequest("/agent/requests", {
      method: "POST",
      body: {
        message,
        language: "vi",
        conversation_id: sessionStore.getConversationId(),
      },
    });
    pending.remove();
    latestRequestId = data?.request_id || "";
    if (data?.conversation_id) sessionStore.setConversationId(data.conversation_id);
    updateConversationLabels();

    const returnRequestId = pickReturnRequestId(data);
    const tags = [data?.intent, data?.status]
      .filter(Boolean)
      .map((value) => String(value).toUpperCase());
    appendMessage(
      "assistant",
      data?.message || "Backend đã xử lý nhưng không trả thông điệp.",
      { tags, returnRequestId },
    );
    input.value = "";
  } catch (error) {
    pending.remove();
    const extra = error.status >= 500
      ? "\n\nNếu đây là yêu cầu trả hàng, backend có thể đã lưu yêu cầu trước khi gặp lỗi. Hãy kiểm tra trạng thái trước khi gửi lại để tránh tạo yêu cầu trùng."
      : "\n\nNội dung vẫn được giữ trong ô nhập để bạn có thể sửa hoặc sao chép.";
    appendMessage("assistant", `${error.message}${extra}`);
    toast(error.message, "error");
  } finally {
    busy = false;
    $("send-button").disabled = false;
    input.disabled = false;
    input.focus();
  }
}

function resetConversation() {
  sessionStore.newConversationId();
  latestRequestId = "";
  $("chat-messages").replaceChildren();
  appendMessage(
    "assistant",
    "Cuộc trò chuyện mới đã sẵn sàng. Bạn muốn kiểm tra điều kiện hay gửi yêu cầu trả hàng?",
  );
  updateConversationLabels();
}

export function initializeChat({ apiRequest, onOpenRequest }) {
  const input = $("chat-input");
  updateConversationLabels();

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt;
      input.focus();
    });
  });

  $("chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const message = input.value.trim();
    if (message) void sendChatMessage(message, input, apiRequest);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  $("new-conversation").addEventListener("click", resetConversation);
  $("chat-messages").addEventListener("click", (event) => {
    const button = event.target.closest("[data-open-admin]");
    if (button) onOpenRequest?.(button.dataset.openAdmin);
  });

  $("copy-conversation").addEventListener("click", async () => {
    const id = sessionStore.getConversationId();
    try {
      await navigator.clipboard.writeText(id);
      toast("Đã sao chép Conversation ID.", "success");
    } catch {
      toast(id);
    }
  });
}
