# User Navigation Flowchart

## 1. Overview
The user interface for **Kora** is built using Streamlit (`src/ui/app.py`) following a flat, card-based modern design system with automatic OS-level light/dark mode adaptation. Navigation is strictly gated by authentication: unauthenticated users are contained within an **Authentication Gate**, while authenticated users access a **two-column layout** featuring a fixed sidebar with a 2×2 icon navigation grid and an active corpus selector.

---

## 2. Complete User Navigation Flowchart

```mermaid
flowchart TD
    %% Styling Classes
    classDef entryStyle fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef authStyle fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#b45309;
    classDef navStyle fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#334155;
    classDef viewStyle fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#15803d;
    classDef actionStyle fill:#ede9fe,stroke:#7c3aed,stroke-width:1.5px,color:#5b21b6;
    classDef alertStyle fill:#fee2e2,stroke:#dc2626,stroke-width:1.5px,color:#991b1b;

    %% Entry
    Start([User Opens http://localhost:8501]):::entryStyle --> CheckAuth{Is Authenticated?<br/>st.session_state access_token}

    %% Authentication Gate
    subgraph AuthGate ["Authentication Gate (Unauthenticated State)"]
        CheckAuth -- No --> AuthTabs{Select Tab}:::authStyle

        %% Sign In
        AuthTabs -- "Sign In" --> SignInForm["Sign In Tab\n(Username/Email + Password)"]:::authStyle
        SignInForm --> SubmitLogin["Click 'Sign in →'"]:::actionStyle
        SubmitLogin --> ValidateLogin{"Valid Credentials?\nPOST /auth/login"}
        ValidateLogin -- Yes --> SetSession["Store JWT Token & Username\nSet is_authed = True"]:::actionStyle
        ValidateLogin -- No --> LoginError["Display Inline Error Message"]:::alertStyle

        %% Sign Up
        AuthTabs -- "Sign Up" --> SignUpForm["Create Account Tab\n(Username, Email, Password, Full Name,\nSecurity Question, Security Answer)"]:::authStyle
        SignUpForm --> SubmitRegister["Click 'Create account →'"]:::actionStyle
        SubmitRegister --> ValidateRegister{"Valid Registration?\nPOST /auth/register"}
        ValidateRegister -- Yes --> RegSuccess["Redirect to Sign In Tab with\nPrefilled Username Notice"]:::actionStyle
        ValidateRegister -- No --> RegError["Display Validation Error"]:::alertStyle

        %% Password Recovery
        SignInForm --> ForgotPwBtn["Click 'Forgot password?'"]:::actionStyle
        ForgotPwBtn --> ResetStep1["Step 1: Enter Username/Email"]:::authStyle
        ResetStep1 --> FetchQuestion{"Fetch Question?\nGET /auth/security-question"}
        FetchQuestion -- Found --> ResetStep2["Step 2: Display Security Question\nInput Answer & New Password"]:::authStyle
        FetchQuestion -- Not Found --> ResetError1["Display 'User not found'"]:::alertStyle
        ResetStep2 --> SubmitReset["Click 'Reset password →'\nPOST /auth/reset-password"]:::actionStyle
        SubmitReset --> VerifyAnswer{"Correct Answer?"}
        VerifyAnswer -- Yes --> ResetSuccess["Password Reset! Redirect to Sign In"]:::actionStyle
        VerifyAnswer -- No --> ResetError2["Display 'Incorrect answer'"]:::alertStyle
    end

    %% Authenticated App Shell
    SetSession --> AppShell["Load Authenticated App Shell"]:::navStyle
    CheckAuth -- Yes --> AppShell

    subgraph AuthenticatedShell ["Authenticated Application Core (src/ui/app.py)"]
        AppShell --> Sidebar["Sidebar Layout:\n- Kora Brand Logo\n- 2x2 Navigation Grid\n- Active Corpus Selector\n- Live Eval 2x2 Metrics Card\n- Sign Out Button"]:::navStyle

        Sidebar --> SwitchCorpus{"User Changes Active Corpus?"}
        SwitchCorpus -- Yes --> AutoClear["Side-Effect: Auto-Clear Current Chat Messages\nReset st.session_state['messages']"]:::actionStyle
        AutoClear --> NavRouter
        SwitchCorpus -- No --> NavRouter{Active View in\n2x2 Nav Grid}

        %% 1. Chat View
        subgraph ViewChat ["View 1: 💬 Chat & Analysis (page == 'chat')"]
            NavRouter -- "nav_chat" --> ChatScreen["Main Chat Canvas\n- Corpus Status Banner\n- Prior Turn Conversation History\n- Chat Prompt Input Box"]:::viewStyle
            ChatScreen --> UserSubmitsQuery["User Submits Query via st.chat_input"]:::actionStyle
            UserSubmitsQuery --> QueryPipeline["Stream POST /query (NDJSON)"]:::actionStyle
            QueryPipeline --> StageRetrieving["Live Banner: 'Retrieving relevant passages...'"]:::viewStyle
            StageRetrieving --> StageReranking["Live Banner: 'Reranking candidates with cross-encoder...'"]:::viewStyle
            StageReranking --> StageGenerating["Live Banner: 'Synthesizing response with Groq Cloud...'"]:::viewStyle
            StageGenerating --> DisplayResponse["Render Assistant Response:\n- Grounded Answer Markdown\n- Confidence Badge (✓ High / ⚠ Medium)\n- Expandable Source Passage Cards\n- Action Buttons: Copy / Regenerate"]:::viewStyle
        end

        %% 2. Ingest View
        subgraph ViewIngest ["View 2: ⬆ Add Sources (page == 'ingest')"]
            NavRouter -- "nav_ingest" --> IngestScreen["Ingestion Dashboard\n- Multi-URL Input Textarea (Max 3 URLs)\n- Session Radio: Existing vs New Session\n- Custom Session Label Field"]:::viewStyle
            IngestScreen --> SubmitIngest["Click 'Ingest Sources' -> POST /ingest"]:::actionStyle
            SubmitIngest --> IngestProcessing["Display Real-Time Ingest Spinner"]:::actionStyle
            IngestProcessing --> IngestResults["Display Chunk Statistics & Status Cards"]:::viewStyle
            IngestResults --> SourceList["List Indexed Sources with 🗑 Granular Delete Button\nDELETE /sessions/{session_id}/sources"]:::viewStyle
        end

        %% 3. History View
        subgraph ViewHistory ["View 3: 🕐 History (page == 'history')"]
            NavRouter -- "nav_hist" --> HistoryScreen["Chronological Conversational History\n- Grouped Accordions by Session\n- Query & Answer Pair\n- Cited Sources Metadata & Timestamps"]:::viewStyle
        end

        %% 4. Profile View
        subgraph ViewProfile ["View 4: 👤 Profile (page == 'profile')"]
            NavRouter -- "nav_prof" --> ProfileScreen["User Profile & Settings\n- Account Information Card (Username, Email, Full Name, Created At)\n- Update Password Form (POST /auth/change-password)\n- Danger Zone: Delete Account Modal (DELETE /auth/account)"]:::viewStyle
        end

        %% Sign Out
        Sidebar --> ClickSignOut["Click 'Sign out' Button"]:::actionStyle
        ClickSignOut --> ClearToken["Clear access_token, username & Session State\nRerun to Auth Gate"]:::entryStyle
        ClearToken --> AuthTabs
    end
```

---

## 3. UI Navigation Logic & Side Effects

### 3.1 Corpus Switching Side Effect
When a user switches the active corpus via the sidebar dropdown (`st.session_state["active_corpus_selection"]`), `app.py` triggers an intentional **context auto-clear**:
```python
_prev = st.session_state.get("_prev_corpus_id")
if _prev is not None and active_session_id != _prev:
    st.session_state["messages"] = []
    st.session_state["chat_history"] = []
    st.session_state["_corpus_switched_notice"] = True
st.session_state["_prev_corpus_id"] = active_session_id
```
**Rationale**: Eliminates cross-document hallucination by ensuring that previous conversation context from Paper A does not contaminate questions asked against Paper B.

### 3.2 Real-Time NDJSON Streaming State Updates
During query execution in the Chat View, the client reads the HTTP stream line-by-line:
1. `{"stage": "retrieving"}`: UI displays an amber pulse indicator.
2. `{"stage": "reranking"}`: UI transitions badge to cross-encoder evaluation status.
3. `{"stage": "generating"}`: UI shows LLM synthesis state.
4. `{"stage": "done", "answer": ..., "sources": [...]}`: The progress indicator disappears and is replaced by the full markdown response, citation badges, and source accordions.
5. `{"stage": "error", "detail": ...}`: The container renders a red error banner without crashing the interface.
