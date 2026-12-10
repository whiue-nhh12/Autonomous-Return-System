import { apiRequest, idempotentPost } from "./api-client.js";
import { $, escapeHtml, shortId, toast } from "./ui.js";

const state = {
  returnRequestId: "",
  proposals: [],
};

function setAdminFeedback(message, type = "") {
  const element = $("admin-feedback");
  element.textContent = message;
  element.className = `lookup-feedback ${type}`.trim();
}

function badgeClass(proposal) {
  if (proposal.status !== "completed") return "badge-neutral";
  if (proposal.outcome === "approve") return "badge-approve";
  if (proposal.outcome === "reject") return "badge-reject";
  if (proposal.outcome === "manual_review") return "badge-review";
  return "badge-neutral";
}

function proposalLabel(proposal) {
  if (proposal.status !== "completed") {
    return proposal.status === "needs_clarification"
      ? "CẦN BỔ SUNG THÔNG TIN"
      : String(proposal.status || "UNKNOWN").toUpperCase();
  }
  return ({
    approve: "ĐỀ XUẤT DUYỆT",
    reject: "ĐỀ XUẤT TỪ CHỐI",
    manual_review: "CẦN ADMIN XEM XÉT",
  })[proposal.outcome] || "CHƯA CÓ KẾT QUẢ";
}

function renderObjectList(object, emptyText = "Không có dữ liệu") {
  const entries = Object.entries(object || {});
  if (!entries.length) return `<li><span>${escapeHtml(emptyText)}</span></li>`;
  return entries.map(([key, value]) => {
    const renderedValue = value && typeof value === "object" ? JSON.stringify(value) : value;
    return `<li><span>${escapeHtml(key.replaceAll("_", " "))}</span><span>${escapeHtml(renderedValue)}</span></li>`;
  }).join("");
}

function renderChecks(checks) {
  if (!Array.isArray(checks) || !checks.length) {
    return '<div class="check-item">Chưa có bước kiểm tra.</div>';
  }
  return checks.map((check) => {
    const status = String(check.status || "unknown").toLowerCase();
    const statusClass = status === "fail" ? "fail" : status === "unknown" ? "unknown" : "";
    const explanation = check.message || check.detail || check.explanation || "";
    return `<div class="check-item"><span class="check-status ${statusClass}">${escapeHtml(status.toUpperCase())}</span><span><strong>${escapeHtml(check.code || "check")}</strong>${explanation ? ` · ${escapeHtml(explanation)}` : ""}</span></div>`;
  }).join("");
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.valueOf())
    ? String(value)
    : new Intl.DateTimeFormat("vi-VN", { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function renderProposal(proposal) {
  const canApprove = proposal.status === "completed"
    && ["approve", "manual_review"].includes(proposal.outcome)
    && !proposal.decision_action;
  const canReject = proposal.status === "completed"
    && ["reject", "manual_review"].includes(proposal.outcome)
    && !proposal.decision_action;
  const policyVersions = Object.entries(proposal.policy_versions || {});
  const policyHtml = policyVersions.length
    ? policyVersions.map(([doc, version]) => `<li><span>${escapeHtml(doc)}</span><span>v${escapeHtml(version)}</span></li>`).join("")
    : "<li><span>Không có phiên bản policy</span></li>";
  const decision = proposal.decision_action
    ? `<div class="proposal-decision"><strong>Admin đã ${proposal.decision_action === "approve" ? "duyệt" : "từ chối"}.</strong> ${escapeHtml(proposal.decision_note || "")} · ${escapeHtml(formatDate(proposal.decided_at))}</div>`
    : "";

  return `<article class="proposal-card">
    <div class="proposal-card-head"><div><div class="proposal-id">PROPOSAL ${escapeHtml(shortId(proposal.proposal_id, 10))} · ${escapeHtml(formatDate(proposal.evaluated_at))}</div><h3>${escapeHtml(proposalLabel(proposal))}</h3></div><span class="badge ${badgeClass(proposal)}">${escapeHtml(proposal.status || "unknown").toUpperCase()}</span></div>
    <p class="proposal-message">${escapeHtml(proposal.assessment_message || "")}</p>
    <div class="proposal-details">
      <section class="detail-box"><h4>THÔNG TIN YÊU CẦU</h4><ul class="detail-list">${renderObjectList(proposal.claim_facts)}</ul></section>
      <section class="detail-box"><h4>PHIÊN BẢN CHÍNH SÁCH</h4><ul class="detail-list">${policyHtml}</ul>${proposal.policy_version_ref ? `<div class="proposal-meta">REF ${escapeHtml(shortId(proposal.policy_version_ref, 11))}</div>` : ""}</section>
      <section class="detail-box"><h4>CÁC BƯỚC KIỂM TRA</h4><div class="check-stack">${renderChecks(proposal.checks)}</div></section>
      <section class="detail-box"><h4>LÝ DO / THÔNG TIN CÒN THIẾU</h4><ul class="detail-list">${renderObjectList({ reasons: proposal.reason_codes || [], missing_fields: proposal.missing_fields || [] })}</ul></section>
    </div>
    <div class="proposal-foot"><span class="proposal-meta">ENGINE ${escapeHtml(proposal.decision_engine_version || "—")} · RULE ${escapeHtml(proposal.rule_set_version || "—")}</span><div class="proposal-actions"><button class="action-button approve" type="button" data-decision="approve" data-proposal="${escapeHtml(proposal.proposal_id)}" ${canApprove ? "" : "disabled"}>Duyệt</button><button class="action-button reject" type="button" data-decision="reject" data-proposal="${escapeHtml(proposal.proposal_id)}" ${canReject ? "" : "disabled"}>Từ chối</button></div></div>
    ${proposal.evidence_refs?.length ? `<div class="proposal-decision">Bằng chứng: ${proposal.evidence_refs.map(escapeHtml).join(" · ")}</div>` : ""}
    ${decision}
  </article>`;
}

function renderProposals(proposals) {
  const list = $("proposal-list");
  if (!proposals?.length) {
    list.innerHTML = '<div class="empty-state"><span class="empty-icon">⌕</span><strong>Chưa có proposal</strong><p>Yêu cầu này chưa có lịch sử đánh giá.</p></div>';
    return;
  }
  list.innerHTML = proposals.map(renderProposal).join("");
}

function renderProposalLoadError(message) {
  $("proposal-list").innerHTML = `<div class="empty-state error-state"><span class="empty-icon">!</span><strong>Không tải được proposal</strong><p>${escapeHtml(message)}</p></div>`;
}

export async function loadProposals(returnRequestId = $("return-request-id").value.trim()) {
  if (!returnRequestId) {
    setAdminFeedback("Nhập Return Request ID trước.", "error");
    return;
  }
  if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(returnRequestId)) {
    const message = "Return Request ID cần có định dạng UUID.";
    setAdminFeedback(message, "error");
    renderProposalLoadError(message);
    return;
  }
  state.returnRequestId = returnRequestId;
  $("return-request-id").value = returnRequestId;
  $("load-proposals").disabled = true;
  $("reevaluate-button").disabled = true;
  $("receive-button").disabled = true;
  $("refund-button").disabled = true;
  setAdminFeedback("Đang tải proposal…");

  try {
    const proposals = await apiRequest(`/admin/returns/${encodeURIComponent(returnRequestId)}/proposals`);
    state.proposals = Array.isArray(proposals) ? proposals : [];
    renderProposals(state.proposals);
    $("reevaluate-button").disabled = false;
    $("receive-button").disabled = false;
    $("refund-button").disabled = false;
    setAdminFeedback(`${state.proposals.length} proposal đã tải cho request ${shortId(returnRequestId)}.`, "success");
  } catch (error) {
    state.proposals = [];
    renderProposalLoadError(error.message);
    setAdminFeedback(error.message, "error");
    toast(error.message, "error");
  } finally {
    $("load-proposals").disabled = false;
  }
}

async function decideProposal(proposalId, action) {
  const note = $("decision-note").value.trim();
  if (!note) {
    toast("Nhập ghi chú trước khi duyệt hoặc từ chối.", "error");
    $("decision-note").focus();
    return;
  }
  try {
    const result = await idempotentPost(
      `decision:${proposalId}`,
      `/admin/return-proposals/${encodeURIComponent(proposalId)}/decision`,
      { action, note },
    );
    toast(`Đã ghi quyết định ${action}. Trạng thái request: ${result.return_status}.`, "success");
    await loadProposals(state.returnRequestId);
  } catch (error) {
    toast(error.message, "error");
    setAdminFeedback(error.message, "error");
  }
}

async function reevaluateRequest() {
  const id = state.returnRequestId;
  if (!id) return;
  $("reevaluate-button").disabled = true;
  try {
    const result = await idempotentPost(`reevaluate:${id}`, `/admin/returns/${encodeURIComponent(id)}/reevaluate`);
    toast(`Đã lưu đánh giá lại: ${result.status}${result.outcome ? ` / ${result.outcome}` : ""}.`, "success");
    await loadProposals(id);
  } catch (error) {
    toast(error.message, "error");
    setAdminFeedback(error.message, "error");
  } finally {
    $("reevaluate-button").disabled = false;
  }
}

async function markReceived() {
  const id = state.returnRequestId;
  const note = $("receipt-note").value.trim();
  if (!id || !note) {
    toast("Chọn request và nhập ghi chú kiểm tra hàng.", "error");
    return;
  }
  $("receive-button").disabled = true;
  try {
    const result = await idempotentPost(
      `receive:${id}`,
      `/admin/returns/${encodeURIComponent(id)}/receive`,
      { note },
    );
    setAdminFeedback(`Request đã chuyển sang ${result.return_status}.`, "success");
    toast(`Đã ghi nhận ${result.return_status}.`, "success");
  } catch (error) {
    setAdminFeedback(error.message, "error");
    toast(error.message, "error");
  } finally {
    $("receive-button").disabled = false;
  }
}

function isPositiveMoney(value) {
  if (!/^\d{1,10}(?:\.\d{1,2})?$/.test(value)) return false;
  return BigInt(value.replace(".", "")) > 0n;
}

async function initiateRefund() {
  const id = state.returnRequestId;
  const amount = $("refund-amount").value.trim();
  const paymentId = $("payment-id").value.trim();
  const note = $("refund-note").value.trim();
  if (!id || !amount || !note) {
    toast("Chọn request, nhập số tiền và ghi chú refund.", "error");
    return;
  }
  if (!isPositiveMoney(amount)) {
    toast("Số tiền phải lớn hơn 0 và có tối đa 2 chữ số thập phân.", "error");
    $("refund-amount").focus();
    return;
  }

  $("refund-button").disabled = true;
  try {
    const result = await idempotentPost(
      `refund:${id}`,
      `/admin/returns/${encodeURIComponent(id)}/initiate-refund`,
      { amount, payment_id: paymentId || null, note },
    );
    setAdminFeedback(`Refund ${shortId(result.refund_id)} đã tạo ở trạng thái ${result.refund_status}.`, "success");
    toast(`Đã tạo refund ${result.refund_status} · ${result.amount} ${result.currency}.`, "success");
  } catch (error) {
    setAdminFeedback(error.message, "error");
    toast(error.message, "error");
  } finally {
    $("refund-button").disabled = false;
  }
}

export function initializeAdmin({ setView }) {
  $("proposal-search").addEventListener("submit", (event) => {
    event.preventDefault();
    void loadProposals();
  });
  $("proposal-list").addEventListener("click", (event) => {
    const button = event.target.closest("[data-decision]");
    if (button && !button.disabled) void decideProposal(button.dataset.proposal, button.dataset.decision);
  });
  $("reevaluate-button").addEventListener("click", () => void reevaluateRequest());
  $("receive-button").addEventListener("click", () => void markReceived());
  $("refund-button").addEventListener("click", () => void initiateRefund());

  return {
    openRequest(returnRequestId) {
      setView("admin");
      $("return-request-id").value = returnRequestId;
      void loadProposals(returnRequestId);
    },
  };
}
