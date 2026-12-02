# dtag — Kiến trúc hệ thống agent và luồng dữ liệu

Tài liệu này mô tả **dtag**, một trợ lý dữ liệu nhiều agent viết trên LangChain + LangGraph, gồm hai phần:

1. **Kiến trúc**: các thành phần, trách nhiệm của từng thành phần và các nguyên tắc ràng buộc chúng.
2. **Luồng dữ liệu**: dữ liệu đi qua hệ thống thế nào trong một lượt hỏi đáp, cái gì được đưa cho LLM và cái gì không.

Các quy tắc bắt buộc khi sửa code nằm trong [AGENTS.md](../AGENTS.md). Tài liệu này giải thích *vì sao* hệ thống được dựng như vậy.

---

## Phần 1 — Kiến trúc

### 1.1 Tổng quan: hub-and-spoke

Hệ thống có **một coordinator (hub)** và **nhiều subagent (spoke)**. Mọi giao tiếp đi theo đường
`coordinator → subagent → coordinator`; subagent không bao giờ gọi nhau.

```mermaid
flowchart LR
    UI[Streamlit UI<br/>ui/app.py] -- HTTP /chat --> API[FastAPI<br/>src/api/app.py]
    API -- ainvoke --> CO

    subgraph CO[Coordinator - LangGraph StateGraph]
        direction TB
        PLAN[plan] --> ROUTE{route}
        ROUTE -- Send x N --> RUN[run_agent]
        RUN --> ADV[advance]
        ADV --> ROUTE
        ROUTE --> ANS[answer]
    end

    RUN -. typed input .-> Q[query]
    RUN -. typed input .-> A[analyse]
    RUN -. typed input .-> C[chart]
    RUN -. typed input .-> D[dashboard]
    RUN -. typed input .-> S[smalltalk]

    Q --> DB[(Postgres<br/>read-only + RLS)]
    A --> T1[[tools: dataframe,<br/>calculator, time, draw_chart]]
    D --> T2[[tool: draw_chart]]
    C --> T3[[ChartBoard]]
```

| Vai trò | Thành phần | Làm gì |
|---|---|---|
| Hub | `Coordinator` ([src/agent/graph.py](../src/agent/graph.py)) | Sở hữu hội thoại, lập kế hoạch, điều phối, xử lý lỗi và viết câu trả lời cuối |
| Lập kế hoạch | `Planner` ([src/agent/planner.py](../src/agent/planner.py)) | LLM chọn agent nào chạy, theo stage nào, và viết yêu cầu tự đủ nghĩa cho từng agent |
| Spoke | `query`, `analyse`, `chart`, `dashboard`, `smalltalk` ([src/agent/](../src/agent/)) | Mỗi agent làm một việc chuyên biệt, nhận input có kiểu và trả output có kiểu |
| Tool | [src/tool/](../src/tool/) | Code deterministic để LLM của subagent gọi; không có LLM bên trong |
| Hạ tầng | [src/base/](../src/base/), [src/security/](../src/security/), [src/util/](../src/util/) | Contract, registry, DB, prompt, policy, validator, compiler, chart renderer |

### 1.2 Nguyên tắc nền tảng

1. **Subagent không thừa hưởng ngữ cảnh của coordinator.** Subagent chỉ nhận đúng input model của nó (Pydantic). Nó không thấy lịch sử hội thoại, state của graph hay output của agent khác, trừ khi coordinator chép rõ ràng một giá trị vào input.
2. **LLM quyết định, code tính toán.** LLM chỉ sinh ra *cấu trúc*: query plan, chart spec, KPI spec, layout. Còn mọi con số và mọi câu SQL đều do code deterministic tạo ra:
   - SQL do compiler sinh ra từ plan;
   - thống kê do pandas tính;
   - chart do Plotly vẽ;
   - phép tính do tool `calculator` thực hiện.
3. **Kiểm tra rồi phản hồi lại cho LLM.** Mọi thứ LLM sinh ra đều được code kiểm tra. Lỗi có thể sửa sẽ được gửi lại cho LLM dưới dạng thông báo cụ thể ("unknown column X; available: …") để nó thử lại, trong số lần thử giới hạn.
4. **Dữ liệu lớn không đi qua LLM.** LLM thấy profile thống kê và vài dòng mẫu, không bao giờ thấy toàn bộ bảng. Dữ liệu đi giữa các agent qua state của coordinator, không qua prompt.
5. **Lỗi nghiệp vụ là dữ liệu, không phải exception.** Subagent trả `status = "ok" | "refused" | "error"` kèm `message`. Exception bất ngờ được coordinator bắt ở ranh giới `run_agent`.
6. **Không hard-code.** Tên model, giới hạn và timeout nằm trong `Settings`; prompt nằm trong file có version; quyền truy cập nằm trong `policy.yaml`; giao diện chart nằm trong `theme/chart.yaml`.

### 1.3 Các lớp và chiều phụ thuộc

```
src/api/  (composition root: runtime.py, app.py)
   │  khởi tạo và nối mọi thứ một lần
   ▼
src/agent/*  ──phụ thuộc──►  src/base/* (contracts) · src/tool/* · src/util/* · src/security/*
```

- `base/`, `util/`, `tool/` và `security/` **không** import từ `agent/` hay `api/`.
- Các subagent **không** import lẫn nhau. Kiểu dữ liệu dùng chung giữa các agent (ví dụ `Finding`, `AnalysisItem`) nằm trong [src/base/contracts.py](../src/base/contracts.py).
- Coordinator chỉ biết contract (`SubAgent`, `AgentSpec`) và `AgentRegistry`, không biết class cụ thể của agent nào.

| Thư mục | Nội dung chính |
|---|---|
| `src/api/` | `runtime.py`: composition root, khởi tạo DB, policy, metadata, theme, các agent, registry và graph. `app.py`: các endpoint HTTP, xác thực và vẽ figure |
| `src/agent/` | `graph.py` (coordinator), `planner.py`, và mỗi subagent một module |
| `src/base/` | `agent_prop.py` (`AgentSpec`, `SubAgent`), `agent_registry.py`, `contracts.py`, `state.py`, `prompt.py`, `llm.py`, `db.py`, `metadata.py`, `tool_loop.py`, `theme.py`, `trace.py` |
| `src/tool/` | `time.py` (`resolve_time`), `calculator.py`, `dataframe.py` (`aggregate_data`, `describe_data`), `chart.py` (`draw_chart`) |
| `src/util/` | `query_plan.py`, `validator.py`, `compiler.py`, `joins.py`, `profile.py`, `transform.py`, `chart.py`, `kpi.py` |
| `src/security/` | `principal.py` (ai đang hỏi), `policy.py` (bảng, cột và metric được phép; scope filter) |
| `src/prompt/` | `<agent>/<name>.v<N>.md` (Jinja2). `PromptRegistry` luôn lấy version cao nhất |

### 1.4 Contract của subagent

Mỗi subagent khai báo một `AgentSpec` ([src/base/agent_prop.py](../src/base/agent_prop.py)):

| Trường | Ý nghĩa |
|---|---|
| `name` | Tên duy nhất; planner chỉ được chọn trong danh sách tên này (enum) |
| `description` | Mô tả để định tuyến: làm gì, khi nào dùng, khi nào **không** dùng. Planner đọc nguyên văn mô tả này |
| `input_model` / `output_model` | Pydantic model; đây là toàn bộ "giao diện" của agent |
| `context_inputs` | Các mục ngữ cảnh mà agent tiêu thụ (`dataset`, `analysis`); xem 1.6 |
| `model`, `timeout_s` | Tham chiếu model (lấy từ `Settings`) và timeout cho mỗi lần chạy |

Agent được đăng ký vào `AgentRegistry` khi khởi động (sau đó registry bị `freeze()`). Coordinator tìm agent qua registry, không import trực tiếp.

### 1.5 Coordinator: graph LangGraph

```mermaid
stateDiagram-v2
    [*] --> plan
    plan --> END_: direct_answer (không cần agent)
    plan --> run_agent: route → Send cho mỗi step của stage 1
    run_agent --> advance: các nhánh song song gộp lại
    advance --> run_agent: route → stage tiếp theo
    advance --> answer: hết stage, hoặc dừng sớm
    answer --> END_
    END_ --> [*]
```

| Node | Trách nhiệm |
|---|---|
| `plan` | Gọi `Planner` với lịch sử gần đây (`coordinator_history_messages`) và **bản tóm tắt** ngữ cảnh hội thoại. Ghi `stages`, đặt `stage = 0`, và reset `results` của lượt mới |
| `route` | Với stage hiện tại, tạo **một `Send` cho mỗi step**; LangGraph chạy chúng song song. Mỗi `Send` mang một `AgentCall`: step, `TaskContext` dựng riêng cho step đó, và id của các mục được đưa vào |
| `run_agent` | Dựng input model của agent từ `TaskContext` (chỉ lấy các field agent khai báo), chạy với `timeout_s`, và bắt mọi exception. Kết quả được ghi thành `AgentResult` |
| `advance` | Gộp kết quả của stage: đăng ký dataset mới vào ngữ cảnh hội thoại, gắn id dataset vào các step sau đang chờ (`awaiting → refs`), và quyết định dừng sớm |
| `answer` | Nếu kết quả duy nhất là một `reply` trực tiếp (smalltalk) thì trả nguyên văn. Nếu không, LLM của coordinator viết câu trả lời từ kết quả **đã thu gọn** (bảng chỉ còn vài dòng đầu, field lớn bị lược bỏ) |

**State** ([src/base/state.py](../src/base/state.py)), chỉ coordinator đọc:

| Field | Nội dung | Vòng đời |
|---|---|---|
| `messages` | Lịch sử hội thoại (reducer `add_messages`) | Toàn bộ thread |
| `question`, `principal` | Câu hỏi của lượt hiện tại và người hỏi | Mỗi lượt |
| `stages`, `stage` | Kế hoạch và chỉ số của stage kế tiếp | Mỗi lượt |
| `results` | `AgentResult` của các agent đã chạy; các nhánh song song nối thêm vào | Reset mỗi lượt |
| `context` | `ConversationContext`: các dataset theo id (`ds1`, `ds2`, …) | **Giữ qua các lượt** |
| `answer` | Câu trả lời cuối | Mỗi lượt |

**Quy tắc dừng sớm** (`advance`): lượt dừng khi một bước *lấy dữ liệu* (agent sinh dataset) bị refused hoặc error, hoặc khi *mọi* bước trong stage đều lỗi. Các lỗi khác, ví dụ chart lỗi nhưng analysis cùng stage vẫn chạy được, không làm dừng lượt; câu trả lời cuối sẽ giải thích lỗi đó.

State được lưu bằng checkpointer (hiện là `InMemorySaver`) theo `thread_id = "<user_id>:<thread_id>"`, nên người dùng này không tiếp tục được thread của người khác.

### 1.6 Ngữ cảnh: vocabulary cố định giữa coordinator và subagent

[src/base/contracts.py](../src/base/contracts.py) định nghĩa **vocabulary** duy nhất mà coordinator có thể chép vào input của subagent. Subagent "xin" một giá trị bằng cách khai báo field có đúng tên đó:

| Field trong input model | Nguồn |
|---|---|
| `question` | Yêu cầu tự đủ nghĩa do planner viết riêng cho step này |
| `principal` | Người dùng đã xác thực (lấy từ token phía server) |
| `columns`, `rows`, `truncated` | Dataset gắn với context input `dataset` của agent |
| `analysis` | Analysis gần nhất của stage trước **trong cùng plan, trên cùng dataset** (context input `analysis`) |

Có hai loại mục ngữ cảnh:

- **Dataset** là mục *được lưu* trong `ConversationContext` qua nhiều lượt, có id (`ds1`, …), giữ tối đa `coordinator_max_datasets`. Planner có thể tham chiếu dataset cũ bằng `refs: {"dataset": "ds2"}`.
- **Analysis** là *kết quả* chỉ sống trong một plan, không có id và không tham chiếu được. Step cần analysis phải đặt sau một step `analyse` trong cùng plan. Planner kiểm tra điều này.

Coordinator nhận diện output theo **quy ước tên field**, không phân tích văn bản:

| Output có field | Ý nghĩa | Hàm |
|---|---|---|
| `columns` + `rows` | Sinh ra một dataset cho các stage sau | `dataset_from` |
| `summary` + `findings` | Một analysis, đưa được vào input `analysis` của step sau | `analysis_from` |
| `charts` | Danh sách chart spec; API vẽ figure từ dataset mà run đó nhận | `chart_specs_from` |
| `charts` + `kpis` | Một dashboard, hiển thị như một trang | `dashboard_from` |
| `reply` | Câu trả lời trực tiếp cho người dùng, trả nguyên văn | `reply_from` |

### 1.7 Planner

Planner ([src/agent/planner.py](../src/agent/planner.py)) là một lần gọi structured output, có retry:

- **Schema dựng từ registry:** tên agent là một enum, nên model không thể bịa tên agent. Plan là danh sách phẳng các step có số `stage`; danh sách phẳng dễ sinh ổn định hơn list lồng nhau với model nhỏ.
- **Prompt** ([src/prompt/coordinator/plan.v6.md](../src/prompt/coordinator/plan.v6.md)) liệt kê mỗi agent với mô tả và các nhãn suy ra từ contract của nó: `[fetches a table]`, `[needs a table …]`, `[produces one analysis result]`, `[replies to the user directly …]`, kèm context input và bản tóm tắt các dataset hiện có.
- **Suy ra `awaiting`:** nếu một step đứng sau stage có sinh dataset, input `dataset` của nó tự động chờ dataset đó, và `refs` mâu thuẫn bị bỏ. Model không phải tự làm việc này.
- **Plan bị trả lại cho model sửa** khi:
  - một agent xuất hiện hơn một lần;
  - agent trả lời trực tiếp không đứng một mình;
  - agent cần dataset nhưng chưa có dataset nào;
  - `refs` trỏ tới id không tồn tại;
  - có hai bước lấy dữ liệu trước một step đang chờ dataset;
  - một input kết quả bắt buộc (`analysis`) không có step tạo ra nó ở stage trước;
  - đặt `refs` cho input kết quả.

### 1.8 Các subagent

| Agent | Input | LLM làm gì | Code làm gì | Output |
|---|---|---|---|---|
| **query** | `question`, `principal` | Sinh `QueryPlan` có cấu trúc (bảng, dimension, metric, filter, time grain…), có thể gọi `resolve_time` trước | Sửa lỗi nhỏ, kiểm tra theo policy của principal, suy ra join từ khóa ngoại, compile ra SQL có tham số, chạy trên DB read-only + RLS | `columns`, `rows`, `truncated`, `plan`, `sql` → **dataset** |
| **analyse** | `question`, dataset | Phase 1: tool loop (`aggregate_data`, `describe_data`, `calculator`, `resolve_time`, `draw_chart`). Phase 2: báo cáo có cấu trúc | pandas tính profile (trend, contribution, outlier, correlation); tool thực hiện mọi phép tính; `ChartBoard` kiểm tra chart | `summary`, `findings` (mỗi finding có thể trỏ `chart: N`), `caveats`, `charts`, `profile` → **analysis** |
| **chart** | `question`, dataset | Một `ChartSpec` dạng structured output (dùng cho yêu cầu chỉ cần vẽ) | `ChartBoard.submit` kiểm tra spec, trả lỗi để LLM sửa | `charts` (1 spec) |
| **dashboard** | `question`, dataset, `analysis` | Phase 1 (tùy chọn): thêm tối đa `dashboard_max_extra_charts` chart tổng quan bằng `draw_chart`. Phase 2: layout gồm title, summary, KPI spec, thứ tự và độ rộng chart | pandas tính KPI (kèm so sánh kỳ trước nếu có cột ngày); sắp xếp chart; insight lấy nguyên từ finding của analysis | `title`, `summary`, `kpis`, `charts` (spec + `width`), `insights`, `caveats` |
| **smalltalk** | `question` | Trả lời chào hỏi và câu hỏi "bạn làm được gì" | Chỉ được dùng các sự thật được inject: mô tả của các agent, bảng và metric mà role được phép | `reply` → trả thẳng cho người dùng |

**Mẫu hai phase** ([src/base/tool_loop.py](../src/base/tool_loop.py)): tool loop (phase 1) và structured output (phase 2) được tách riêng, để cách bind tool (`tool_choice` auto/any/none, `strict`) là lựa chọn cấu hình và không xung đột với structured output. Nếu tool loop chạm `recursion_limit`, phần việc đã làm vẫn được giữ và chuyển sang phase 2.

### 1.9 Tool

Tool là code deterministic có schema Pydantic. Kết quả trả về là `ToolResult`, và lỗi được trả trong kết quả thay vì raise, để LLM tự phản ứng.

| Tool | Dùng bởi | Chức năng |
|---|---|---|
| `resolve_time` | query, analyse | Chuyển "quý trước", "3 tháng gần đây" thành khoảng ngày chính xác. "Hôm nay" do runtime inject |
| `calculator` | analyse | Tính toán chính xác (pct_change, share, cagr…) qua `ast` với whitelist, không dùng `eval` |
| `aggregate_data`, `describe_data` | analyse | Group, filter, aggregate trên DataFrame của lần chạy, kết quả bị cắt bớt số dòng. Số lần gọi bị giới hạn mỗi lần chạy |
| `draw_chart` | analyse, dashboard (và `ChartBoard.submit` cho chart agent) | Nhận `ChartSpec`, kiểm tra bằng `check_chart` (transform → repair → validate → kiểm kích thước) rồi trả số chart hoặc lỗi. `ChartBoard` gắn với dữ liệu của một lần chạy và giới hạn cả số chart lẫn số lần thử |

Chart chỉ tồn tại dưới dạng **spec** trong state. Figure Plotly được vẽ ở API bằng `render_figure(spec, rows của dataset mà run đã nhận, theme)`, nên dữ liệu không bị nhân bản trong state và màu sắc luôn theo theme, không bao giờ do LLM chọn.

### 1.10 Bảo mật dữ liệu

```mermaid
flowchart LR
    TOK[Bearer token] -->|Settings.api_tokens| P[Principal<br/>user_id, role]
    P --> V[validator<br/>bảng/cột/metric được phép,<br/>giới hạn join/row/IN]
    PL[policy.yaml] --> V
    V --> CMP[compiler<br/>identifier đã kiểm tra,<br/>giá trị là bound parameter,<br/>bọc scope_filters]
    CMP --> DB[(Postgres<br/>READ ONLY transaction,<br/>set_config app.user_id/app.role → RLS,<br/>statement_timeout)]
```

- `Principal` **luôn** lấy từ token phía server, không bao giờ từ body request hay output của LLM.
- LLM không viết SQL. Nó viết `QueryPlan`; validator so plan với policy và metadata; compiler chỉ đưa identifier đã được kiểm tra vào SQL, còn mọi giá trị đều là bound parameter.
- Hai lớp chặn theo dòng: `scope_filters` trong policy (compiler bọc bảng thành subquery có filter) và Row-Level Security của Postgres (qua `set_config`). Mọi truy vấn chạy trong transaction read-only, có timeout.

### 1.11 Hạ tầng xuyên suốt

- **Composition root** ([src/api/runtime.py](../src/api/runtime.py)): nơi duy nhất khởi tạo hạ tầng (DB pool, chat model, policy, metadata, theme) và inject qua constructor.
- **Cấu hình** ([src/config.py](../src/config.py)): `Settings` (pydantic-settings, đọc từ env và `.env`). Model của từng agent có thể khác nhau (`MODEL_QUERY`, `MODEL_DASHBOARD`, …).
- **Prompt** có version; thêm prompt mới thì tạo `vN+1` thay vì sửa file cũ.
- **Logging và trace** ([src/base/trace.py](../src/base/trace.py)): mỗi dòng log có trường `agent` (gắn qua `agent_scope`, đi theo async context vào cả nhánh song song). Ở mức DEBUG, `TraceHandler` ghi từng lần gọi LLM và tool.

---

## Phần 2 — Luồng dữ liệu

### 2.1 Một lượt từ đầu đến cuối

```mermaid
sequenceDiagram
    autonumber
    participant U as UI (Streamlit)
    participant A as API /chat
    participant G as Coordinator graph
    participant P as Planner LLM
    participant S as Subagent(s)
    participant L as Answer LLM

    U->>A: POST /chat {question, thread_id?} + Bearer token
    A->>A: token → Principal; thread_id = user_id:thread
    A->>G: ainvoke({messages, question, principal})
    G->>G: checkpointer nạp state cũ (messages, context)
    G->>P: lịch sử gần đây + tóm tắt context
    P-->>G: stages [[query], [analyse], [dashboard]]
    loop mỗi stage
        G->>S: Send(AgentCall) cho từng step (song song)
        S-->>G: output model (status, payload)
        G->>G: advance: đăng ký dataset, gắn refs, có dừng sớm không?
    end
    G->>L: question + kết quả đã thu gọn
    L-->>G: answer
    G-->>A: state cuối (answer, stages, results, context)
    A->>A: vẽ figure từ chart spec + dataset; Decimal → số JSON
    A-->>U: {thread_id, answer, stages, runs[figures, dashboard]}
    U->>U: hiển thị chat; dashboard → thẻ + canvas bên phải
```

### 2.2 Chi tiết từng bước

**① Vào hệ thống (API)**
- `ChatRequest` được kiểm tra: `question` dài 1–4000 ký tự, `thread_id` khớp `^[A-Za-z0-9_-]{1,64}$`.
- `get_principal` so token bằng `secrets.compare_digest`, sai thì trả 401.
- Input của graph chỉ gồm tin nhắn mới, câu hỏi và principal. `context` và `messages` cũ được checkpointer nạp lại theo `thread_id`.

**② Lập kế hoạch (`plan`)**
- Planner thấy: system prompt có danh sách agent và tóm tắt dataset, ví dụ `dataset ds1 (latest): fetched for: …; columns: …; 72 rows`, cùng N tin nhắn gần nhất.
- Planner **không** thấy dữ liệu, chỉ thấy tóm tắt.
- Kết quả là các stage gồm các `Step(agent, request, refs, awaiting)`. `request` là câu lệnh tự đủ nghĩa, vì subagent không thấy hội thoại (ví dụ "cái đó cho tháng 3" phải được viết lại thành yêu cầu đầy đủ).

**③ Định tuyến (`route`) và dựng input**

Với mỗi step của stage hiện tại, coordinator dựng một `TaskContext`:

1. `question = step.request`, `principal = state.principal`.
2. Nếu agent có input `dataset`: lấy theo `refs` nếu có, không thì lấy dataset mới nhất. Nếu input vẫn đang `awaiting` (stage trước không sinh ra dataset) thì không đưa gì, và không bao giờ lùi về dataset cũ.
3. Nếu agent có input `analysis`: lấy analysis thành công gần nhất của các stage trước **trên cùng dataset id**.

Sau đó `TaskContext.input_for(input_model)` chỉ chép những field mà model khai báo. Thiếu field bắt buộc thì run đó thành `status="error", message="missing input: …"`, không có exception.

**④ Chạy agent (`run_agent`)**
- Agent chạy với `asyncio.wait_for(timeout_s)`.
- Output được `model_dump()` rồi ghi thành `AgentResult(stage, agent, request, status, message, output, inputs={"dataset": "ds1"}, duration_ms)`.
- Các nhánh song song cùng nối vào `results` nhờ reducer.

**⑤ Gộp stage (`advance`)**
- Output nào có `columns` + `rows` trở thành `Dataset` mới (`ds{n+1}`, với `source` là request đã lấy nó) và được thêm vào `ConversationContext`; dataset cũ nhất bị loại khi vượt giới hạn.
- Các step ở stage sau đang `awaiting` dataset được gắn id vừa sinh vào `refs`.
- Nếu bước lấy dữ liệu lỗi, hoặc cả stage lỗi, thì nhảy thẳng tới `answer`.

**⑥ Viết câu trả lời (`answer`)**
- Smalltalk: trả nguyên văn `reply`, không gọi LLM.
- Các trường hợp khác: `compact_output` thu gọn output (`rows` chỉ còn `coordinator_preview_rows` dòng kèm `row_count`; field nào quá `coordinator_field_max_chars` thì được thay bằng `<omitted>`), rồi đưa cho LLM theo prompt [answer.v2.md](../src/prompt/coordinator/answer.v2.md). LLM chỉ được dùng các con số có trong kết quả.

**⑦ Trả về và hiển thị**
- API duyệt `results`:
  - run có `charts` (chart, analyse) → `figures` (`figures[N-1]` ứng với `chart: N` của finding);
  - run dashboard → `dashboard` (KPI, insight, caveat, và từng chart đã vẽ kèm `width`).
- Figure luôn được vẽ từ **đúng dataset mà run đó nhận**, tức là các dòng mà spec đã được kiểm tra trên đó.
- Figure chỉ tồn tại trong response, không ghi vào state.
- Số `Decimal` từ DB được chuyển thành số JSON.
- UI:
  - bảng hiển thị dạng dataframe;
  - chart hiện ngay trong khung chat;
  - dashboard hiện thành thẻ "Mở dashboard ↗", mở canvas bên phải với KPI (`st.metric` kèm % thay đổi), lưới chart rộng toàn trang hoặc nửa trang, insight và caveat;
  - lượt nào có dashboard thì chart và analysis của lượt đó chỉ hiện trong canvas.

### 2.3 Ví dụ: "Tạo dashboard doanh thu 2026 theo tháng và khu vực"

**Plan** (sau khi planner tự suy ra `awaiting`):

```text
stage 1: query      request="Doanh thu và số đơn năm 2026 theo tháng và khu vực"
stage 2: analyse    request="Phân tích doanh thu 2026 theo tháng và khu vực ..."   awaiting=[dataset]
stage 3: dashboard  request="Dashboard tổng quan doanh thu 2026 ..."              awaiting=[dataset]
```

**Stage 1 — query**

```text
input   QueryAgentIn{question, principal{user_id: 7, role: "rep"}}
LLM     → QueryPlan{metrics:[revenue, order_count], dimensions:[orders.order_date by month, customers.region],
                    filters:[order_date between 2026-01-01..2026-12-31]}
code    validate (role rep: không có cột email, scope_filters theo sales_rep_id) → join từ FK → SQL có tham số
DB      READ ONLY, app.user_id=7 → 24 dòng
output  {status: ok, columns:[month, region, revenue, order_count], rows:[...24], truncated: false, sql, plan}
advance → context.datasets["ds1"]; analyse và dashboard: awaiting → refs {dataset: ds1}
```

**Stage 2 — analyse**

```text
input   AnalyseAgentIn{question, columns, rows(24), truncated}
code    profile_frame(df) → trend theo tháng, contribution theo region, outlier...
LLM     thấy profile + 5 dòng mẫu (không thấy 24 dòng)
  tool  aggregate_data(group_by=[region]) → kết quả pandas
  tool  draw_chart({line, x: month, y:[revenue], color: region}) → {"status":"ok","chart":1}
  tool  draw_chart({bar, x: region, y:[revenue], aggregate: sum}) → {"status":"ok","chart":2}
LLM     báo cáo có cấu trúc: findings[{statement, evidence, chart: 1}, ...]
output  {status: ok, summary, findings, caveats, charts:[spec1, spec2], profile}
```

**Stage 3 — dashboard**

```text
input   DashboardAgentIn{question, columns, rows(24), analysis{summary, findings, caveats, charts:[spec1, spec2]}}
        (coordinator lấy analysis của stage 2 vì cùng dataset ds1)
phase 1 LLM thấy danh sách chart đã có; nếu thiếu góc nhìn tổng quan → draw_chart → chart 3
phase 2 LLM → layout{title, summary, kpis:[{sum revenue, compare_by: month}, ...],
                     layout:[{chart:1, full}, {chart:2, half}, {chart:3, half}]}
code    validate_kpi + compute_kpi (pandas): revenue tháng gần nhất = X, so với tháng trước +Y%
output  {status: ok, title, summary, kpis:[{label, value, period, previous, delta_pct}], charts:[spec + width],
         insights: findings của analyse, caveats}
```

**Response** (rút gọn):

```json
{
  "thread_id": "…",
  "answer": "Doanh thu 2026 tăng … Bạn có thể mở dashboard trong canvas.",
  "stages": [[{"agent": "query"}], [{"agent": "analyse"}], [{"agent": "dashboard"}]],
  "runs": [
    {"agent": "query",     "output": {"rows": [...]}, "figures": [], "dashboard": null},
    {"agent": "analyse",   "output": {"findings": [...]}, "figures": [{...}, {...}], "dashboard": null},
    {"agent": "dashboard", "inputs": {"dataset": "ds1"}, "figures": [],
     "dashboard": {"title": "…", "kpis": [...], "charts": [{"width": "full", "figure": {...}}], "insights": [...]}}
  ]
}
```

### 2.4 Lượt tiếp theo trong cùng thread

`context` được giữ qua các lượt, `results` thì không. Ví dụ:

| Lượt | Câu hỏi | Plan | Dữ liệu |
|---|---|---|---|
| 1 | "Doanh thu 2025 theo tháng" | `query` | tạo `ds1` |
| 2 | "Còn 2026?" | `query` (planner viết lại thành "Doanh thu 2026 theo tháng") | tạo `ds2` (latest) |
| 3 | "Vẽ biểu đồ cái đó" | `chart` | không truy vấn lại; dùng `ds2` (latest) |
| 4 | "Vẽ cái của 2025" | `chart` với `refs={"dataset": "ds1"}` | dùng `ds1` |
| 5 | "Gộp thành dashboard" | `analyse` → `dashboard` | dùng dataset mới nhất. Analysis và chart cũ **không** được dùng lại, vì kết quả chỉ sống trong plan; `analyse` chạy lại trên dataset có sẵn |

### 2.5 Ranh giới: cái gì đưa cho LLM, cái gì không

| LLM | Thấy | Không bao giờ thấy |
|---|---|---|
| Planner | Mô tả agent, tóm tắt dataset (nguồn, cột, số dòng), N tin nhắn gần nhất | Dữ liệu dòng, output của agent |
| Query | Request, metadata schema và metric mà role được phép | Dữ liệu (chỉ sinh plan), principal từ client |
| Analyse | Profile pandas, vài dòng mẫu, kết quả tool (đã cắt bớt dòng) | Toàn bộ bảng, hội thoại |
| Chart | Profile từng cột, vài dòng mẫu | Toàn bộ bảng; không chọn màu |
| Dashboard | Profile từng cột, danh sách chart (type, title, trục), summary và findings của analysis | Dòng dữ liệu; không tự tính KPI |
| Answer | Kết quả đã thu gọn (vài dòng đầu, field lớn bị lược bỏ) | Figure, toàn bộ bảng |

Bảng dữ liệu đầy đủ chỉ nằm ở hai nơi: trong `ConversationContext` (state) và trong input của subagent khai báo `dataset`. Figure chỉ nằm trong HTTP response.

### 2.6 Đường đi của lỗi

| Tình huống | Xử lý |
|---|---|
| LLM sinh structured output sai schema | Agent bắt `OutputParserException`/`ValidationError` và yêu cầu LLM sửa (trong số lần thử) |
| Plan, spec hoặc KPI không khớp dữ liệu hay policy | Gửi lỗi cụ thể lại cho LLM; hết lượt thử thì `status="error"`, hoặc dashboard bỏ phần sai và ghi caveat |
| Người dùng không có quyền hoặc dữ liệu không trả lời được câu hỏi | `status="refused"` kèm `message`, và lượt dừng nếu đó là bước lấy dữ liệu |
| Tham số tool sai schema | Tool loop trả `ToolMessage(status="error")` để model sửa |
| Subagent quá timeout hoặc gặp exception bất ngờ | `run_agent` bắt lại, `status="error"`; chi tiết chỉ ghi vào log |
| Planner không tạo được plan hợp lệ | `PlanError` → HTTP 502 "could not plan an answer; please rephrase" |
| Lỗi provider LLM hoặc graph | HTTP 502; chi tiết chỉ ghi vào log |

### 2.7 Mở rộng hệ thống

- **Thêm subagent:** làm theo checklist ở [AGENTS.md §1.4](../AGENTS.md). Planner tự thấy agent mới qua registry. Nếu agent cần dữ liệu thì khai báo `ContextInput(kind="dataset")`; nếu cần kết quả của agent khác thì thêm loại kết quả vào contracts (như `analysis`) thay vì gọi trực tiếp agent đó.
- **Thêm tool dùng chung:** đặt trong `src/tool/`, giữ deterministic, gắn với dữ liệu của một lần chạy nếu cần, trả lỗi trong kết quả. Agent nào cần thì tự bind tool đó.
- **Đổi giao diện chart:** sửa `theme/chart.yaml`, không phải sửa code.
- **Đổi quyền truy cập:** sửa `policy.yaml` (roles, deny_columns, scope_filters, metrics, limits).
