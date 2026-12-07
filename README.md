# Lab 02 — Đánh giá các Mô hình OCR và Vision-Language Model Nhẹ trên Ảnh Tài liệu Bị Che khuất (OPRB)

**Sinh viên thực hiện:** Lê Bảo Phúc — MSSV: `24122021`  
**Môn học:** Xử lý Ngôn ngữ Tự nhiên (NLP)

Repository này chứa mã nguồn notebook đánh giá trên Kaggle, kết quả thực nghiệm chi tiết, bảng/biểu đồ tổng hợp và mã nguồn báo cáo LaTeX cho bài thực hành đánh giá không tinh chỉnh (*zero-shot*) 5 mô hình nhẹ dưới 1 tỷ tham số (3 mô hình OCR và 2 mô hình VLM) trên bộ chuẩn **OPRB (Occluded Pages Restoration Benchmark)**.

---

## 1. Cấu trúc thư mục

```text
Lab02/
├── LabOCR.pdf                                          # Đề bài và yêu cầu báo cáo
├── README.md                                           # Tài liệu hướng dẫn và tổng hợp kết quả
├── requirements.txt                                    # Thư viện Python cần thiết
├── .gitignore
├── notebooks/
│   ├── OPRB_OCR1_GOT_OCR2_560M_Kaggle.ipynb            # Notebook đánh giá GOT-OCR-2.0 (560M)
│   ├── OPRB_OCR2_Florence2_Large_770M_Kaggle.ipynb     # Notebook đánh giá Florence-2-large-ft (770M)
│   ├── OPRB_OCR3_Nougat_Base_350M_Kaggle.ipynb         # Notebook đánh giá Nougat-Base (350M)
│   ├── OPRB_VLM1_SmolVLM_500M_Kaggle.ipynb             # Notebook đánh giá SmolVLM-500M-Instruct
│   ├── OPRB_VLM2_InternVL3_1B_Kaggle.ipynb             # Notebook đánh giá InternVL3-1B-hf (938M)
│   ├── OPRB_Compare_All_5_Models_Report.ipynb          # Notebook tổng hợp & vẽ biểu đồ so sánh 5 mô hình
│   └── OPRB_Qwen2_5_VL_3B_Test_Evaluation.ipynb        # Notebook mẫu ban đầu của môn học
├── outputs/                                            # Kết quả chạy thực tế trên Kaggle (CSV, PNG, JSON)
│   ├── oprb_ocr1_got_ocr2_560m_results/
│   ├── oprb_ocr2_florence2_large_770m_results/
│   ├── oprb_ocr3_nougat_base_350m_results/
│   ├── oprb_vlm1_smolvlm_500m_results/
│   └── oprb_vlm2_internvl3_1b_results/
├── oprb_comparison_report/                             # Bảng CSV & biểu đồ PNG so sánh gộp 5 mô hình
└── report_latex/                                       # Mã nguồn LaTeX báo cáo (main.tex + figures/*.pdf)
```

---

## 2. Thiết lập thực nghiệm & Khả năng tái lập

- **Bộ dữ liệu:** `kpurkayastha/OPRB` (chỉ sử dụng ảnh đầu vào `test/*/img/` và nhãn gốc `test/*/gt/` để chấm điểm).
- **Tập con đánh giá đồng nhất:** Lấy mẫu phân tầng **1.500 trang** (`1.000 text` + `500 nontext`) trên 6 loại che khuất (`Black_Ink`, `White_Burnt`, `White_Whitener`, `Through_Dust`, `Through_Stamp`, `Sim`) bằng phân bổ phần dư lớn nhất và `RANDOM_SEED = 42` kết hợp SHA-256 theo từng cặp vùng–loại. Cả 5 notebook khớp cùng mã kiểm chứng `Manifest SHA256 = 6564c53982a11ca3`.
- **Xử lý nhãn gốc:** Sửa điều kiện đọc nhãn 10 cột của DocBank trong `gt/` và lọc bỏ các token bố cục ảo (`##LTLine##`, `##LTFigure##`).
- **Phần cứng & Cấu hình:** NVIDIA Tesla T4 (`15 GiB VRAM`), `torch.float16`, `do_sample=False`, `max_new_tokens=1024`. Nhóm OCR chạy với `BATCH_SIZE = 8`, nhóm VLM chạy với `BATCH_SIZE = 4`; cả 5 mô hình đều được đo thêm độ trễ đơn lẻ ở `BS = 1`.

---

## 3. Tóm tắt kết quả trên 1.500 trang OPRB

| Mô hình | Nhóm | Tham số | BS | Mean CER ↓ | Med. CER ↓ | Mean WER ↓ | Token F1 ↑ | BS=1 (s) ↓ | Batch (s) ↓ | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Nougat-Base** (`facebook/nougat-base`) | OCR | 348,7M | 8 | 0,5654 | 0,6144 | **0,6193** | **0,5593** | **6,39** | **1,32** | 1,91 GiB |
| **GOT-OCR-2.0** (`stepfun-ai/GOT-OCR-2.0-hf`) | OCR | 560,5M | 8 | **0,5495** | 0,6067 | 0,7512 | 0,4546 | 18,44 | 20,40 | 13,51 GiB |
| **Florence-2-large-ft** (`florence-community/Florence-2-large-ft`) | OCR | 770,2M | 8 | 0,5810 | **0,6027** | 0,8115 | 0,3989 | 6,46 | 1,95 | 4,43 GiB |
| **InternVL3-1B-hf** (`OpenGVLab/InternVL3-1B-hf`) | VLM | 938,2M | 4 | 0,7565 | 0,7313 | 0,9043 | 0,3682 | 30,65 | 8,13 | 2,82 GiB |
| **SmolVLM-500M-Instruct** (`HuggingFaceTB/SmolVLM-500M-Instruct`) | VLM | 507,5M | 4 | 0,9858 | 0,9745 | 1,0842 | 0,0763 | 15,35 | 9,06 | **1,50 GiB** |

---

## 4. Hướng dẫn chạy lại

### Cài đặt môi trường cục bộ
```bash
pip install -r requirements.txt
```

### Chạy trên Kaggle (`Save Version`)
1. Upload từng notebook trong `notebooks/OPRB_*_Kaggle.ipynb` lên Kaggle.
2. Trong **Settings**: chọn **Accelerator = GPU T4 x2** (hoặc **GPU P100**), bật **Internet = ON**.
3. Chọn **Save Version -> Save & Run All (Commit)**.
4. Dùng `notebooks/OPRB_Compare_All_5_Models_Report.ipynb` để tổng hợp kết quả từ 5 thư mục trong `outputs/`.

### Biên dịch báo cáo LaTeX
Tải thư mục `report_latex/` (`main.tex` và `figures/*.pdf`) lên Overleaf và biên dịch bằng **pdfLaTeX**.
