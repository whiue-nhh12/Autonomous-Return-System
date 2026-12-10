import { sessionStore } from "./session-store.js";
import { setConnection } from "./ui.js";

let connectionReporter = setConnection;

export function setConnectionReporter(reporter) {
  connectionReporter = typeof reporter === "function" ? reporter : setConnection;
}

export class ApiError extends Error {
  constructor(message, { status = null, data = null, kind = "http", requestId = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data;
    this.kind = kind;
    this.requestId = requestId;
  }
}

function apiUrl(path, overrideBase) {
  const base = String(overrideBase ?? sessionStore.getApiBase()).trim().replace(/\/+$/, "") || "/api";
  return `${base}${path.startsWith("/") ? path : `/${path}`}`;
}

function parseBody(raw) {
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return { detail: raw };
  }
}

function validationSummary(detail) {
  if (detail == null || detail === "") return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => item?.msg).filter(Boolean);
    return messages.length ? messages.join("; ") : "Dữ liệu gửi lên chưa hợp lệ.";
  }
  return "Yêu cầu chưa được xử lý.";
}

function errorMessage(status, data) {
  if (status === 401) return "Phiên đăng nhập không hợp lệ hoặc đã hết hạn. Hãy kiểm tra token trong phần Kết nối & phiên.";
  if (status === 403) return "Tài khoản hiện tại không có quyền thực hiện thao tác này.";
  if (status === 404) return validationSummary(data?.detail) || "Không tìm thấy dữ liệu yêu cầu.";
  if (status === 409) return validationSummary(data?.detail) || "Dữ liệu đã thay đổi hoặc thao tác không còn hợp lệ. Hãy tải lại thông tin rồi thử lại.";
  if (status === 422) return validationSummary(data?.detail) || "Thông tin gửi lên chưa đúng định dạng.";
  if (status >= 500) return `Backend gặp lỗi HTTP ${status}. Kết quả xử lý chưa xác định; hãy kiểm tra request trước khi gửi lại để tránh tạo yêu cầu trùng.`;
  return validationSummary(data?.detail) || `Yêu cầu thất bại (HTTP ${status}).`;
}

export async function apiRequest(path, { method = "GET", body, headers = {}, auth = true, baseUrl } = {}) {
  const requestHeaders = { Accept: "application/json", ...headers };
  const token = sessionStore.getToken();
  if (auth && token) requestHeaders.Authorization = `Bearer ${token}`;

  const options = { method, headers: requestHeaders, credentials: "same-origin" };
  if (body !== undefined) {
    requestHeaders["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(apiUrl(path, baseUrl), options);
  } catch {
    connectionReporter("error", "Không kết nối được API");
    throw new ApiError("Không kết nối được backend. Kiểm tra địa chỉ API và trạng thái server.", { kind: "network" });
  }

  const data = parseBody(await response.text());
  const requestId = response.headers.get("x-request-id")
    || response.headers.get("x-correlation-id")
    || data?.request_id
    || null;

  if (response.ok) {
    connectionReporter("connected", "Backend đã phản hồi");
    return data;
  }

  if (response.status === 401 || response.status === 403 || response.status >= 500) {
    connectionReporter("error", response.status >= 500 ? `Backend lỗi HTTP ${response.status}` : "Kiểm tra token/quyền");
  } else {
    connectionReporter("connected", `API phản hồi · HTTP ${response.status}`);
  }
  throw new ApiError(errorMessage(response.status, data), {
    status: response.status,
    data,
    requestId,
  });
}

function pendingIdempotencyKey(scope, body) {
  const bodyKey = JSON.stringify(body ?? null);
  const storageKey = `return-desk:pending:${scope}:${bodyKey}`;
  let key = sessionStorage.getItem(storageKey);
  if (!key) {
    key = sessionStore.makeId();
    sessionStorage.setItem(storageKey, key);
  }
  return { key, storageKey };
}

export async function idempotentPost(scope, path, body) {
  const pending = pendingIdempotencyKey(scope, body);
  const result = await apiRequest(path, {
    method: "POST",
    ...(body === undefined ? {} : { body }),
    headers: { "Idempotency-Key": pending.key },
  });
  sessionStorage.removeItem(pending.storageKey);
  return result;
}
