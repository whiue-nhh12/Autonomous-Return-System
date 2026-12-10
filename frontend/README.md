# Return Desk frontend

A dependency-free browser interface for the current return workflow. It includes:

- Customer chat through `POST /agent/requests`.
- Admin proposal review, reevaluation, approve/reject, receipt confirmation, and refund initiation.
- A session-only bearer token field; the backend remains responsible for authentication and admin authorization.
- A small Python static server that proxies `/api/*` to the backend, avoiding browser CORS setup during local development.

The browser code is split into native JavaScript modules under `modules/`: `api-client.js` handles HTTP and admin idempotency keys, `session-store.js` owns tab-scoped settings, `chat.js` owns the customer conversation, `admin.js` owns proposal actions, and `ui.js` contains shared DOM helpers.

## Run locally

Start the backend first, then from the repository root run:

```powershell
python frontend/server.py
```

Open <http://127.0.0.1:4173>. The proxy defaults to `http://127.0.0.1:8000`.

To use another backend URL in PowerShell:

```powershell
$env:BACKEND_URL = "http://127.0.0.1:8000"
python frontend/server.py
```

In **Kết nối & phiên**, enter a valid bearer access token. An active admin token is required for the admin actions. The app keeps the token in the current browser tab's `sessionStorage` and clears it when that tab's session ends.

Use **Kiểm tra API** in the connection dialog to call `GET /health` through the currently entered API base. It checks backend liveness only, not database or RAG readiness.

## Current API limits reflected in the UI

- There is no endpoint to list every return request, so admins open one by pasting its request UUID.
- The manager chat endpoint does not currently accept a client `Idempotency-Key`. If a chat request times out, check whether it was saved before sending the same return request again.
- Failed chat messages stay in the composer. A backend 5xx is shown as an uncertain result, and the UI does not automatically retry it.
- Refund initiation creates `PENDING` plus an outbox event; this UI does not imply that money has already been transferred.
- For a deployed frontend, serve `/api` through a same-origin reverse proxy to the backend, or configure the backend's CORS policy and set the API base URL in the UI.
