# UEH_domainant_ABSA

## Cấu trúc thư mục

```
src/
├── main.py                 # CLI entry point (crawl, recrawl, cold_start, pipe, expand_gold)
├── app.py                   # Gradio backend cho `pipe --backend api` (deploy Colab/HF Space, xem "Deploy" bên dưới)
├── crawlers/                 # Selenium crawler Facebook (feed-scroll + keyword recrawl)
├── preprocessors/             # clean -> dedup -> select -> filter -> chuẩn bị golden/unlabeled
├── models/                     # UTrustDABSA -- model ABSA joint (1 encoder + 3 head) + baselines
├── pipes/                       # lệnh `pipe`: crawl -> preprocess -> infer+explain -> dashboard
├── visualizers/                   # render dashboard HTML/JS cho `pipe`
├── utils/                          # hằng số dùng chung, schema nhãn, log
├── configs/                         # cấu hình group Facebook, từ khóa recrawl, guideline gán nhãn, label_maps.json
└── data/
    ├── raw/group_feed/                      # dữ liệu thô từ crawler
    └── preprocessed/
        ├── golden/                           # train/val/test.parquet (val/test cố định, chỉ train tăng)
        └── unlabeled/                         # unlabeled.parquet (chỉ dòng đã qua filter)
```

## Cold-start

Giai đoạn chuẩn bị dữ liệu và huấn luyện mô hình từ đầu (không phụ thuộc trạng thái chạy trước đó ngoài golden/unlabeled đã có sẵn cục bộ): thu thập dữ liệu thô, xử lý thành tập golden (có nhãn) + unlabeled, rồi huấn luyện mô hình.

### Crawl

```bash
python3 main.py crawl                              # feed-scroll toàn bộ, không giới hạn
python3 main.py crawl --max-posts-per-group 500     # dừng mỗi group sau 500 post
python3 main.py crawl --oldest-post-days 30         # chỉ lấy post trong 30 ngày gần nhất
python3 main.py recrawl                             # tìm kiếm theo từ khóa (configs/recrawl_keywords.yml),
                                                     # tiếp cận post cũ mà feed-scroll không cuộn tới
python3 main.py recrawl --max-posts-per-query 20    # dừng mỗi từ khóa sau 20 post
python3 main.py cold_start crawl --max-posts-per-group 500 --max-posts-per-query 20
                                                     # crawl rồi recrawl, 1 lệnh -- dừng luôn nếu crawl fail
```

### Preprocess

```bash
python3 main.py cold_start preprocess               # validate golden -> clean/dedup/select/filter raw
                                                     # -> preprocessed/unlabeled/unlabeled.parquet
                                                     # + golden-candidate queue (preprocessed/golden/_pending/)

python3 main.py expand_gold draft \
  --queue-csv data/preprocessed/golden/_pending/candidates_<ts>.csv \
  --model qwen3:14b --num-ctx 8192                  # LLM gán nháp (cần Ollama đang chạy), xuất Excel review

python3 main.py expand_gold import \
  --review-xlsx <đã review>.xlsx \
  --candidates-csv data/preprocessed/golden/_pending/candidates_<ts>.csv
                                                     # sau khi người review xong: nối dòng KEEP vào
                                                     # golden/train.parquet (val/test không đổi)
```

### Training

```bash
python3 main.py cold_start train                              # UTrustDABSA -- model chính (1 encoder + 3 head)
python3 main.py cold_start train --self-training --self-training-rounds 3 --tau-thresh 0.5 \
  --mc-dropout-passes 5 --uncertainty-thresh 0.1               # + bán giám sát trên unlabeled_pool
python3 main.py cold_start train --freeze-encoder --max-train-examples 16 --epochs 1
                                                                # smoke test không cần GPU thật

python3 main.py cold_start baseline semeval train-ate           # baseline 1: SemEval-2014 -- ATE riêng
python3 main.py cold_start baseline semeval train-classifier    #   -- classifier riêng (luôn dùng gold span khi train)
python3 main.py cold_start baseline semeval evaluate             #   -- eval end-to-end (span dự đoán, không phải gold)
python3 main.py cold_start baseline ueh-multitask train           # UEHmultitask: tái cài nguyen2026ueh (PhoBERT + 10 head)
python3 main.py cold_start baseline ueh-multitask evaluate
python3 main.py cold_start baseline llm-zeroshot                 # baseline 3: LLM zero-shot qua Ollama
                                                                   # (mặc định gemma4 -- khác model đã dùng draft gold)
```

## Pipe

Vận hành pipeline cho **một** group Facebook trong **một** cửa sổ thời gian gần đây (khác `cold_start`, vốn chạy không giới hạn cho toàn bộ group đã cấu hình): crawl -> preprocess -> infer+explain -> dashboard (`outputs/pipe/<group>_<timestamp>/report.html`).

```bash
python3 main.py pipe --group UEH_NhomHocTap --period week \
  --backend api --backend-url <user>/<space hoặc https://xxxx.gradio.live>
                                            # backend api: infer/explain chạy trên backend đã deploy (xem "Deploy" bên dưới)
python3 main.py pipe --group UEH_NhomHocTap --period week --backend local --checkpoint <ckpt>.pt
                                            # backend local: infer/explain chạy ngay trên máy này (cần đủ RAM/GPU)
python3 main.py pipe --group UEH_NhomHocTap --period week --retry <batch_name>
                                            # crawl đã xong nhưng bước sau lỗi -- bỏ qua crawl, chạy lại từ preprocess
```

`--period` ánh xạ sang số ngày lấy dữ liệu (day/week/month/quarter = 1/7/30/90). `--backend auto` (mặc định) tự chọn local nếu máy đủ RAM/GPU, ngược lại api. Explain chạy trên toàn bộ batch theo mặc định (`--explain-sample-size` để giới hạn ngẫu nhiên nếu batch quá lớn). Xem `main.py pipe --help` cho đầy đủ flag.

## Models — UTrustDABSA

**UTrustDABSA** (UEH Trust Dominant Aspect-based Sentiment Analysis): 1 bộ mã hóa Transformer
dùng chung (PhoBERT/ViSoBERT/BamiBERT) + 3 head tuyến tính (BIO/Aspect/Sentiment), pooling mềm.
Công thức đầy đủ + lý do thiết kế: `docs/report/Chapter3/s3.tex`.

### File

| File | Vai trò |
|---|---|
| `dataset.py` | Dựng `train`/`val`/`test` trực tiếp từ `data/preprocessed/golden/{train,val,test}.parquet`. |
| `architecture.py` | `UTrustDABSAModel`: encoder + head BIO + pooling mềm $z_i=\sum_k \mathrm{softmax}(q)_k\cdot h_k$ (q = P(B)+P(I) từ chính head BIO) + head Aspect/Sentiment nhận `concat(z_i, CLS)`. |
| `train.py` | CLI train: loss $\lambda_{BIO}L_{BIO}+\lambda_{aspect}L_{aspect}+\lambda_{sentiment}L_{sentiment}$ (mặc định $\lambda=1$ cho cả 3), class weight `sqrt`, AdamW + linear warmup, chọn checkpoint theo trung bình macro-F1 aspect+sentiment trên val. `--self-training` chạy vòng lặp tự huấn luyện trên `unlabeled_pool`, `--mc-dropout-passes` bật lọc pseudo-label theo độ bất định (SeqUST-style, thay vì chỉ ngưỡng τ). `--checkpoint-dir` để tách checkpoint khi sweep nhiều backbone. |
| `infer.py` | Đọc checkpoint, chạy trên **token đã tách từ trước** (list[str], đúng cột `tokens` của gold), trả về $\hat T_i,\hat a_i,\hat p_i,\tau_i$. `--evaluate-test` chạy end-to-end trên `golden/test.parquet`, tính đúng metric format `models/baselines/shared_eval.py` (so được trực tiếp với baseline). |
| `explain.py` | $\varphi_i$ — giải thích, 3 phần/1 head: (1) BIO probs thô (không cần Captum), (2) IG cho Aspect, (3) IG cho Sentiment (`captum`'s `IntegratedGradients` chạy trực tiếp trên embedding, lazy-import; baseline mặc định = embedding trung bình toàn vocab, `--baseline pad` để dùng baseline PAD cũ). Xem "Khác biệt có chủ đích" bên dưới. |
| `check_explain.py` | Đánh giá độ tin cậy (faithfulness) của phần IG trong $\varphi_i$: comprehensiveness, sufficiency, completeness, sanity check (model-randomization) — chạy tổng hợp trên `golden/test.parquet`. |
| `baselines/` | 3 baseline so sánh — xem `main.py --help` (`cold_start baseline semeval/ueh-multitask/llm-zeroshot`). |

Cả `train.py` và `infer.py` được gọi qua `main.py cold_start {train,evaluate,predict}` — không tự chạy CLI riêng (đã gom hết vào `main.py`, xem `models/cli_args.py`).

### Cách chạy

```bash
python3 main.py cold_start train --epochs 3 --batch-size 8
python3 main.py cold_start train --self-training --self-training-rounds 3 --tau-thresh 0.5 \
    --mc-dropout-passes 5 --uncertainty-thresh 0.1
python3 main.py cold_start predict --checkpoint checkpoints/utrustdabsa/best.pt \
    --tokens "Thầy Hùng dạy dễ hiểu nhưng điểm danh gắt"
python3 main.py cold_start evaluate --checkpoint checkpoints/utrustdabsa/best.pt
python3 main.py cold_start explain --checkpoint checkpoints/utrustdabsa/best.pt \
    --tokens "Thầy Hùng dạy dễ hiểu nhưng điểm danh gắt" --n-steps 50
python3 main.py cold_start explain --checkpoint checkpoints/utrustdabsa/best.pt \
    --check-method all --top-k 3 --sanity-sample-size 30 --batch-size 16
python3 main.py cold_start explain --checkpoint checkpoints/utrustdabsa/best.pt \
    --check-method all --baseline pad  # so sánh với baseline PAD cũ (mặc định giờ là mean)
```

Checkpoint mặc định ghi ra `checkpoints/utrustdabsa/best.pt`; kết quả `evaluate`/`predict` ghi ra
`outputs/utrustdabsa/{evaluate,predict}.json` (in ra màn hình đồng thời). Cả 2 thư mục nằm ngang
hàng `data/`, không lồng trong đó -- checkpoint/kết quả là sản phẩm của code chạy, không phải dữ
liệu nguồn. Dùng `--checkpoint-dir`/`--output-dir` để tách riêng khi sweep nhiều backbone.

### Ràng buộc môi trường dev (không GPU, ~2GB RAM trống)

Train đầy đủ (encoder không đóng băng) **bị OOM-killed** ngay bước optimizer/backward đầu tiên
trên máy dev này — giới hạn tài nguyên môi trường, không phải lỗi code. `--freeze-encoder` +
`--max-train-examples` chỉ dùng để verify code chạy đúng (smoke test), không phải train thật.
Train thật cần GPU thuê ngoài (checkpoint thật nằm ở `checkpoints_from_server/`).

### Chưa làm (deferred, có chủ đích)

- **Occlusion qua Captum** — vẫn chưa làm; $\varphi_i$ hiện chỉ có Integrated Gradients (`explain.py`).
- **Discretized Integrated Gradients (DIG, Sanyal & Ren 2021)** — đã thử triển khai (KNN graph trên
  vocab + đường đi monotonic qua embedding từ thật), kết quả trên diagnostic 12 dòng lẫn lộn
  (Sentiment khá hơn PAD, Aspect tệ đi, vẫn còn outlier lớn dù đã lọc token hiếm khỏi candidate)
  — **không áp dụng**, không đáng đầu tư thêm thời gian debug so với lợi ích chưa rõ ràng. Không có
  code nào của thử nghiệm này được giữ lại trong `explain.py`.
- **Temperature scaling** cho $\tau_i$ — $\tau_i$ thô (tích 2 xác suất) đã có trong `infer.py`,
  phần hiệu chỉnh scalar $T$ trên val chưa thêm.
- Warm-start từ checkpoint ATE có sẵn — chưa nối, có chủ đích (công bằng thực nghiệm giữa 3 kiến
  trúc đối sánh), hiện train từ backbone gốc (PhoBERT/BamiBERT/ViSoBERT).

### Khác biệt có chủ đích so với đặc tả trong luận văn

Bản đặc tả ban đầu (thesis) có Algorithm 1 gồm DAPT (bước 1-2) rồi mới tới train + self-training.
Code hiện tại **bỏ DAPT**, chỉ dùng train giám sát + self-training (có MC-dropout uncertainty-aware,
SeqUST-style, Wang et al. 2023) — quyết định có chủ đích: self-training+MC-dropout được đánh giá
SOTA hơn cho đúng bài toán low-resource sequence labeling, còn DAPT tốn thêm 1 giai đoạn train +
phải quản thêm checkpoint encoder riêng cho mỗi backbone khi sweep.

**Self-training mở rộng sang cả 2 baseline** (follow-up công bằng thực nghiệm): ban đầu chỉ có ở
UTrustDABSA (`models/train.py`), có chủ đích cô lập thành "trục ablation" riêng của phương pháp đề
xuất. Sau khi cân nhắc lại tính công bằng khi so sánh 3 kiến trúc, self-training đã được mở rộng
sang `models/baselines/pipeline_semeval.py` (2 vòng self-training tách biệt: ATE tự huấn luyện
trước dựa trên $\tau_{ATE}$ thuần, rồi classifier tự huấn luyện sau dựa trên
$\tau = \tau_{ATE} \cdot \tau_{pred}$ với span do ATE đã huấn luyện xong dự đoán trên dữ liệu
unlabeled) và `models/baselines/ueh_multitask.py` (1 vòng, $\tau$ = xác suất "aspect này được nhắc
tới" nhân xác suất polarity đã chọn, không có $\tau_{ATE}$ vì kiến trúc này không có thành phần
span/ATE). Cùng thuật toán round-loop, cùng 2 cấp patience, cùng hyperparameter mặc định như
UTrustDABSA — chạy qua script riêng `train_baselines_self_training.sh` (không sửa `train.sh` gốc,
vốn là artifact tái lập sweep đầu tiên đã hoàn tất).

**Lớp giải thích $\varphi_i$ (`explain.py`/`check_explain.py`)**: đặc tả ban đầu là
$\varphi_i = (\hat{T}_i, A_i)$ với $A_i$ = Integrated Gradients (IG) nhắm vào 2 head (Aspect,
Sentiment) — chỉ 2 phần giải thích. Code triển khai **3 phần, đúng 1 phần/head**: (1) quyết định
span (head BIO) — **không dùng IG/Captum**, vì head BIO phân loại trực tiếp theo từng token
(không qua pooling/gộp nào làm mờ token nào quyết định), nên bộ ba xác suất $(P_O, P_B, P_I)$ per
từ — vốn model đã tính sẵn nội bộ — CHÍNH LÀ lời giải thích, không cần thuật toán attribution tách
rời; (2) Aspect — IG thật (`LayerIntegratedGradients` trỏ vào layer embedding của encoder, không
sửa `architecture.py`), target = logit lớp Aspect đã chọn; (3) Sentiment — IG thật tương tự,
target = logit lớp Sentiment đã chọn. Occlusion chưa triển khai đợt này — chỉ IG.

Đánh giá $\varphi_i$ bằng comprehensiveness + sufficiency (DeYoung et al. 2020, ERASER) —
`check_explain.py` tự định nghĩa lại theo đúng công thức gốc ERASER
($\text{Comp} = m(x)_{\hat{j}} - m(x\setminus r)_{\hat{j}}$,
$\text{Suff} = m(x)_{\hat{j}} - m(r)_{\hat{j}}$, $r$ = top-k token theo $|A_i|$, mặc định $k=3$,
không sweep nhiều $k$ để tính AOPC như ERASER gốc — giữ đơn giản), phạm vi `golden/test.parquet`
(314 dòng, nhất quán với mọi metric khác của dự án — `span_f1`/`aspect_macro_f1`/...), và
**thêm completeness** (tiên đề toán học riêng của IG, lấy từ `convergence_delta` Captum tự trả về
— không tốn forward pass thêm) và **sanity check** (Adebayo et al. 2018, model-randomization —
kiểm tra kinh điển hay bị bỏ sót, chi phí thấp) — chạy trên tập con nhỏ hơn (`--sanity-sample-size`,
mặc định 30 dòng) vì cần chạy IG thêm 1 lần nữa trên model đã ngẫu nhiên hóa trọng số. Phần
BIO/span không có bài test riêng trong `check_explain.py` — lời giải thích của nó chính là quyết
định thật của model, nên chất lượng của nó đã được đo bởi `span_f1` sẵn có trong
`evaluate_test_set()`.

**Baseline cho IG (`explain.py`)**: baseline ban đầu là toàn token PAD (mọi vị trí, kể cả BOS/EOS)
— chẩn đoán trực tiếp trên dữ liệu thật cho thấy đây là điểm cực đoan hiếm khi model gặp lúc train
(PAD chỉ từng xuất hiện ở cuối câu, chưa từng xuất hiện ở mọi vị trí cùng lúc), khiến đường nội suy
IG cắt qua vùng phi tuyến mạnh của encoder — đo trực tiếp cho thấy `convergence_delta` có lúc lớn
hơn cả `F(input)-F(baseline)` mà nó xấp xỉ (relative error vượt 100%, có dòng hơn 1000% ở head
Sentiment). Đã thử `[MASK]` (baseline tệ hơn hẳn) và DIG (mục "Chưa làm") trước khi chọn
**embedding trung bình toàn vocab** làm baseline mặc định. `ig_attribution_batch()` vì vậy đổi từ
`LayerIntegratedGradients` (baseline phải là token id hợp lệ) sang `IntegratedGradients` chạy trực
tiếp trên embedding (baseline có thể là vector bất kỳ), kèm tính `position_ids` tường minh theo
đúng công thức RoBERTa áp cho cả 2 đầu nội suy. Kết quả full `golden/test` (314 dòng, cả 3
backbone): **completeness giảm 29-82%** so với baseline PAD (PhoBERT sentiment 3.844→1.529,
BamiBERT sentiment 3.342→0.614), comprehensiveness/sufficiency ổn định hoặc nhích nhẹ tốt hơn.
`--baseline pad` vẫn giữ lại để so sánh/tái lập.

## Deploy backend cho `pipe --backend api`

`pipe --backend api` cần một backend `app.py` (Gradio) đang chạy ở đâu đó, expose `/predict_batch`
và `/explain` với cùng shape `LocalBackend` trả về. Hai cách deploy, tùy nhu cầu:

| | Google Colab | Hugging Face Space |
|---|---|---|
| Chi phí | Miễn phí hoàn toàn | Cần HF PRO (Docker/Gradio Space) |
| GPU | Có (free tier Colab) | CPU basic (free tier) |
| Thời lượng URL | Tạm, ~12-72h rồi mất | Chạy 24/7 tới khi bạn tắt |
| Phù hợp cho | Demo/chạy `pipe` từng đợt | Dịch vụ chạy liên tục |

### Google Colab (miễn phí)

**0. Chuẩn bị (làm 1 lần)**: tài khoản Google; file `pipe_colab_code.zip` (đã đóng gói sẵn `app.py`
+ `models/` + `requirements.txt`, không kèm checkpoint) và 1 checkpoint UTrustDABSA đã train (vd
`checkpoints_from_server/phobert/best.pt`), cả hai ở gốc repo.

**1. Upload checkpoint lên Google Drive (làm 1 lần, dùng lại mãi)**: tạo thư mục (vd `utrustdabsa/`)
trên drive.google.com, kéo-thả `best.pt` vào. File vài trăm MB nên qua Drive nhanh hơn nhiều so
với upload thẳng qua trình duyệt mỗi lần mở notebook mới.

**2. Mở notebook**: colab.research.google.com → File → Upload notebook → chọn
`pipe_backend_colab.ipynb`. Runtime → Change runtime type → Hardware accelerator = **GPU** (Colab
đôi khi tự reset về CPU).

**3. Chạy lần lượt từng ô** (Runtime → Run all, hoặc Shift+Enter): mount Drive → upload
`pipe_colab_code.zip` → cài dependency (`gradio`/`transformers`/`captum`, Colab đã có sẵn `torch`
CUDA) → sửa `DRIVE_CHECKPOINT_PATH` cho khớp đường dẫn Drive ở bước 1 → xác nhận
`CUDA available: True` → chạy ô cuối và **để yên, không bấm Stop/đóng tab** trong lúc còn dùng, ô
này in ra `Running on public URL: https://xxxxxxxx.gradio.live` khi model load xong.

**4. Dùng URL với `pipe`**:
```bash
python3 main.py pipe --group <group> --period week --backend api --backend-url https://xxxxxxxx.gradio.live
```

**5. Kết thúc**: đóng tab hoặc Runtime → Disconnect and delete runtime — URL ngừng hoạt động ngay.
Lần sau dùng lại thì lặp lại từ bước 2 (checkpoint đã có sẵn trên Drive nên bước 1 không cần lặp).

### Hugging Face Space (cần HF PRO)

Thao tác thủ công, gắn với tài khoản cá nhân — không phải Claude chạy hộ.

**0. Chuẩn bị**: tài khoản Hugging Face; 1 access token quyền **write** (Settings → Access Tokens);
1 checkpoint UTrustDABSA đã train.

**1. Đăng nhập**:
```bash
cd src
pip install -U huggingface_hub
huggingface-cli login   # hoặc: hf auth login -- dán token write khi được hỏi
```

**2. Tạo Space mới**: huggingface.co/new-space → SDK = **Gradio**, Hardware = **CPU basic** (free
tier đủ dùng), Visibility tùy bạn. Trạng thái "No app file" sau khi tạo là bình thường.

**3. Chuẩn bị thư mục đẩy lên** (root của Space, khác `src/` của repo — chỉ cần đúng phần này):
```
app.py                    # copy từ src/app.py
requirements.txt          # copy từ src/requirements_space.txt, ĐỔI TÊN thành requirements.txt
models/                   # copy nguyên thư mục src/models/ (app.py import từ đây)
checkpoint/best.pt        # copy checkpoint muốn deploy vào đây, đúng tên "best.pt"
```
```bash
mkdir -p /tmp/hf_space_deploy/checkpoint
cp src/app.py /tmp/hf_space_deploy/app.py
cp src/requirements_space.txt /tmp/hf_space_deploy/requirements.txt
cp -r src/models /tmp/hf_space_deploy/models
cp src/checkpoints_from_server/phobert/best.pt /tmp/hf_space_deploy/checkpoint/best.pt
```

**4. (Tùy chọn) đổi backbone khác PhoBERT**: `app.py` đọc `MODEL_NAME` từ biến môi trường (fallback
`vinai/phobert-base`) chỉ khi checkpoint không tự mang theo `model_name` — Space → Settings →
Variables and secrets → thêm `MODEL_NAME` khớp checkpoint đã copy.

**5. Đẩy lên Space** (qua `huggingface_hub`, không cần git):
```python
from huggingface_hub import upload_folder

upload_folder(folder_path="/tmp/hf_space_deploy", repo_id="<username>/<space-name>", repo_type="space")
```

**6. Chờ Space build** từ "Building" → **"Running"** (xem tab Logs nếu lỗi — thường do thiếu file
trong `models/` hoặc `requirements.txt` sai tên/thiếu dòng).

**7-8. Test và dùng**:
```python
from gradio_client import Client

client = Client("<username>/<space-name>")
result = client.predict(
    [{"sample_id": "test1", "tokens": '["Thầy", "Hùng", "dạy", "dễ", "hiểu"]'}],
    256,
    api_name="/predict_batch",
)
```
```bash
python3 main.py pipe --group <group> --period week --backend api --backend-url <username>/<space-name>
```
