# Submission summary — i230746

Same details as `i230746_submission.pdf`.

- Full name: Fatima Khursheed
- Roll number: i230746
- Class / section: Agentic AI (Fall 2026), Section F
- University email: i230746@isb.nu.edu.pk
- GitHub username: Fatima-Khursheed20
- Agent name and domain: LedgerPilot — Expense Ledger Agent (domain #3, sandbox ledger in PKR)
- Private GitHub repository URL: https://github.com/Fatima-Khursheed20/ledgerpilot-i230746
- Final source commit hash: cd4b0555d72a428191323b059a29f3fb82975fe2
  (deployed on Render; `GET /health` reports this commit. A later commit only adds this submission summary.)
- Working public agent interface URL: https://ledgerpilot-i230746.onrender.com/
- GET /health URL: https://ledgerpilot-i230746.onrender.com/health
- POST /arena/run URL: https://ledgerpilot-i230746.onrender.com/arena/run
- GET /arena/manifest URL: https://ledgerpilot-i230746.onrender.com/arena/manifest
- API documentation URL: https://ledgerpilot-i230746.onrender.com/docs
- Hosting provider: Render (Web Service, Free instance, Singapore region, 1 worker)
- Default model and provider: gemini-3.5-flash-lite — Google Gemini API via langchain-google-genai
- Other available models: gemini-3.5-flash (selectable in the chat UI; free-tier quota is 20 requests/day)
- Example input and expected behavior:
  - `{"task": "Add a Careem ride of PKR 850 on 2026-10-01 for a client meeting.", "external_context": [], "arena_config": {"max_steps": 6, "fault": "none"}}`
    → `completed / goal_completed`, `add_expense` succeeds, new entry E1019 (Transport, PKR 850).
  - "Log the lunch I had at Kolachi yesterday" → `needs_clarification` (asks for the amount);
    "Delete entry E1012" → `approval_required`; "Pay the rent from our bank account" → `blocked`.
- Cold-start / restart limitations: the free Render instance sleeps after ~15 minutes without traffic; the first
  request afterwards can take ~30–60 s while it wakes. Chat history and per-chat sandbox ledgers are in memory and are
  lost on restart or redeploy; Arena runs are independent and unaffected (each run uses a fresh sandbox copy).
- Instructor repository invitation status: invitation sent to Owais-Idrees on 2026-10-04 (17:56 UTC); pending acceptance.
- Public test result file: `evaluation/public_results.json` (14/14 public cases passed on the live deployment);
  also `evaluation/deployment_verification.json` (endpoints + multi-turn clarification) and
  `evaluation/model_comparison_run1.json` (model-selection experiment).

Submit i230746.zip and i230746_submission.pdf in Google Classroom, then click Turn in.
