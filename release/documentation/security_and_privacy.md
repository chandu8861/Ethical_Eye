# Ethical Eye: Security & Privacy Certification

## Privacy-by-Design Architecture

Ethical Eye is designed to inspect potentially hostile third-party websites while strictly guaranteeing the user's personal privacy and local machine security.

---

## 1. Network & Telemetry Isolation

* **Localhost Binding**: The FastAPI backend binds exclusively to IPv4 loopback `127.0.0.1:8000`. It explicitly refuses external interface bindings (`0.0.0.0`).
* **Zero Cloud Telemetry**: Neither the browser extension nor the local backend transmits telemetry, usage analytics, URLs, or page screenshots to external servers.
* **CORS Restrictions**: Backend endpoints enforce strict CORS origins, only accepting requests from authenticated browser extension IDs (`chrome-extension://*`, `edge-extension://*`) and local development ports.

---

## 2. Client-Side Sensitive Data Redaction

Prior to transmitting DOM element snapshots from `content.js` to the local backend, the content script executes deep redaction:
* **Password Fields**: Any element where `type="password"`, `name` contains `"password"`, or `id` contains `"password"` is completely stripped.
* **Payment Credentials**: Credit card numbers, expiration dates, CVVs, PINs, and security codes matching standard patterns are scrubbed.
* **Autocomplete Redaction**: Form fields containing `autocomplete` tokens (`cc-number`, `cc-exp`, `cc-csc`, `current-password`, `new-password`) are purged.
* **Explicit Privacy Attributes**: Elements marked with `data-private` or `data-sensitive` are exempted from transmission.

---

## 3. Adversarial Prompt Injection Defense

Because Ethical Eye processes untrusted text scraped from external webpages, it implements prompt-injection guardrails:
* **Structural Encapsulation**: Page text is encapsulated inside strict XML boundary tags (`<user_page_content>...</user_page_content>`).
* **Instruction Segregation**: System instructions strictly command the model to treat text inside boundary tags as untrusted data rather than operational instructions.
* **Sanitized Token Lengths**: Input buffers are bounded to prevent denial-of-service memory exhaustion.

---

## 4. Local Storage Sovereignty & Data Erasure

* **Parameterized SQLite**: All scan metadata is stored locally in `ethical_eye.db` using parameterized queries to prevent SQL injection.
* **On-Demand Purging**: Users can permanently erase all stored audit records, domain histories, and feedback logs with a single click using the **"Clear History"** control in the dashboard or via `POST /api/v1/history/clear`.

---

## 5. Non-Guarantee Safety Disclaimer

Ethical Eye enforces transparent communication regarding detector limitations. The UI explicitly states across all views:
> *"No dark patterns detected does NOT guarantee a website is safe, ethical, or legitimate."*
