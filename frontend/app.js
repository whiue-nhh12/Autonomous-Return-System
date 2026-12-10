import { apiRequest, setConnectionReporter } from "./modules/api-client.js";
import { initializeAdmin } from "./modules/admin.js";
import { initializeChat } from "./modules/chat.js";
import { sessionStore } from "./modules/session-store.js";
import { $, setConnection, toast } from "./modules/ui.js";

const customerView = $("customer-view");
const adminView = $("admin-view");
const settingsDialog = $("settings-dialog");

function setView(name) {
  const isAdmin = name === "admin";
  customerView.hidden = isAdmin;
  adminView.hidden = !isAdmin;
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === name);
  });
  $("breadcrumb-current").textContent = isAdmin ? "ADMIN REVIEW" : "CUSTOMER CARE";
  window.location.hash = isAdmin ? "admin" : "customer";
}

function openSettings() {
  $("api-base").value = sessionStore.getApiBase();
  $("access-token").value = sessionStore.getToken();
  if (typeof settingsDialog.showModal === "function") settingsDialog.showModal();
  else settingsDialog.setAttribute("open", "");
}

function isValidApiBase(value) {
  const candidate = value.trim();
  if (!candidate) return true;
  if (candidate.startsWith("/")) return !/\s/.test(candidate);
  try {
    const parsed = new URL(candidate);
    return ["http:", "https:"].includes(parsed.protocol);
  } catch {
    return false;
  }
}

async function checkBackendConnection() {
  const button = $("test-connection");
  const baseUrl = $("api-base").value.trim() || "/api";
  if (!isValidApiBase(baseUrl)) {
    toast("API Base cần là đường dẫn cùng nguồn hoặc URL HTTP/HTTPS hợp lệ.", "error");
    $("api-base").focus();
    return;
  }
  button.disabled = true;
  const originalLabel = button.textContent;
  button.textContent = "Đang kiểm tra…";
  try {
    const result = await apiRequest("/health", { auth: false, baseUrl });
    if (result?.status !== "ok") {
      setConnection("error", "Phản hồi health không hợp lệ");
      throw new Error("Backend đã phản hồi nhưng endpoint health không trả trạng thái hợp lệ.");
    }
    toast("Đã kết nối tới backend.", "success");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    button.disabled = false;
    button.textContent = originalLabel;
  }
}

function initializeSettings() {
  $("open-settings-side").addEventListener("click", openSettings);
  $("open-settings-top").addEventListener("click", openSettings);
  $("close-settings").addEventListener("click", () => settingsDialog.close());
  $("test-connection").addEventListener("click", () => void checkBackendConnection());

  $("toggle-token").addEventListener("click", () => {
    const input = $("access-token");
    input.type = input.type === "password" ? "text" : "password";
    $("toggle-token").textContent = input.type === "password" ? "Hiện" : "Ẩn";
  });

  $("clear-token").addEventListener("click", () => {
    sessionStore.clearToken();
    $("access-token").value = "";
    toast("Đã xóa token khỏi phiên trình duyệt.", "success");
  });

  $("settings-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const apiBase = $("api-base").value;
    if (!isValidApiBase(apiBase)) {
      toast("API Base cần là đường dẫn cùng nguồn hoặc URL HTTP/HTTPS hợp lệ.", "error");
      $("api-base").focus();
      return;
    }
    sessionStore.setApiBase(apiBase);
    sessionStore.setToken($("access-token").value);
    setConnection("idle", "Chưa gọi API");
    settingsDialog.close();
    toast("Đã lưu cấu hình kết nối cho phiên này.", "success");
  });
}

function initialize() {
  setConnectionReporter(setConnection);
  setConnection("idle", "Chưa gọi API");

  document.querySelectorAll("[data-view]").forEach((button) => {
    button.addEventListener("click", () => setView(button.dataset.view));
  });

  const admin = initializeAdmin({ setView });
  initializeChat({
    apiRequest,
    onOpenRequest: (returnRequestId) => admin.openRequest(returnRequestId),
  });
  initializeSettings();

  if (window.location.hash === "#admin") setView("admin");
}

initialize();
