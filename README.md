# cognate-lab

Nhận diện lỗi suy luận lặp lại **theo lớp tương đương** thay vì khớp cú pháp:
một e-graph (union-find + hash-consing + congruence closure) bão hoà bằng các
luật viết lại sound, schema lỗi là một claim sai cụ thể, và e-matching kích
hoạt khi hai vế của claim mới rơi vào cùng e-class với hai vế của schema.
Mọi census đều exact (số hữu tỉ `Fraction`, đa thức mở rộng làm ground truth),
chỉ dùng thư viện chuẩn Python.

Cảm hứng từ abstract của *Recognizing Recurring LLM Reasoning Mistakes up to
Equivalence and Repairing Them with Certificates* (Cognate, arXiv:2612.38348,
nộp 23/12/2026). Lab này **chỉ đọc abstract**: không tái lập hệ thống, chứng
minh soundness hay số liệu của tác giả (82,4% e-matching so 51,3% cú pháp,
83,8% accuracy, ít hơn 19,8% token — số tác giả báo, chưa tái lập). Mô hình
dưới đây tự định nghĩa tường minh để kiểm chứng cơ chế ở quy mô liệt kê trọn.

## Mô hình

- Biểu thức là tuple `('var', tên)`, `('const', Fraction)`,
  `('add'|'mul'|'sub'|'div', trái, phải)`. Ground truth ngữ nghĩa của biểu
  thức cộng/nhân/trừ là đa thức mở rộng (dict đơn thức → hệ số `Fraction`).
- E-graph bão hoà theo vòng với các luật chọn được: `comm`, `assoc`,
  `identity` (kể cả chèn +0/×1), `distrib` (phân phối + đặt nhân tử chung),
  `fold` (gấp hằng), và hai luật chia **không sound nếu thiếu điều kiện phụ**
  `cancel` ((x·y)/y → x) và `selfdiv` (x/x → 1), có thể guard bằng giả thiết
  biến khác 0.
- Bốn schema lỗi: `(a+b)(a+b) = a²+b²`, `a(b+c) = ab+c`, `a+a = a·a`,
  `ab+ac = a+b+c`. Biến thể của claim sinh bằng BFS ≤2 bước viết lại tương
  đương (giao hoán, kết hợp, chèn đơn vị, phân phối/đặt nhân tử, mở 2=1+1,
  đổi vế) — ngữ nghĩa từng vế không đổi, kiểm bằng đa thức.
- Ba bộ khớp: cú pháp (bằng tuple chính xác/đổi vế), tương tự token
  (Jaccard đa tập ≥ 3/4, proxy cho matcher học được), và e-matching.
- Sửa lỗi (repair): thay vế phải bị claim sai bằng giá trị vế trái suy ra
  được; chứng chỉ là phần dư bằng 0 exact. Đếm cả trường hợp công thức sai
  nhưng **đúng giá trị tình cờ** trên lưới tham số.

## Phát hiện chính (benchmark 10 bảng, ~33 giây)

- **Luật sound không bao giờ gộp sai, nhưng độ đầy đủ phụ thuộc census.**
  Lá {a,b,0,1}, size ≤5 (548 biểu thức, 41 lớp ngữ nghĩa, 13.548 cặp tương
  đương): comm một mình recall 4,81%, comm+assoc 9,06%, thêm identity nhảy
  99,23%, đủ bộ sound 100% với 0 cặp sai, extraction rẻ nhất rút tổng kích
  thước 2660 → 1332. Nhưng bỏ lá đơn vị (lá {a,b,c,2}) thì đủ bộ sound chỉ
  recall 76,27% — thiếu luật mở hằng kiểu 2=1+1 nên `a+a` và `2a` không gặp
  nhau. Ablation lá {a,b,c,0,1} (1055 biểu thức): bỏ identity recall sụp
  100% → 15,92% (hiệu ứng của census nhiều lá 0/1, không phải định luật),
  bỏ comm còn 92,61%, bỏ fold vẫn 100%.
- **E-matching nhận diện mọi biến thể, cú pháp chết sau 2 bước.** 598 claim
  biến thể của 4 schema (bước 0–2): e-match 598/598; cú pháp ở bước 2 là
  0/539; tương tự token 427/539 ở bước 2.
- **Matcher tương tự không có ngưỡng tách được.** Trên 598 claim lỗi và
  3.984 claim đúng (claim đúng + biến thể, đối chiếu 4 schema): ngưỡng 3/5
  nhận 598/598 nhưng bắn nhầm 1.226/3.984; ngưỡng 3/4 nhận 486, bắn nhầm
  318; ngay ngưỡng 1 (đa tập token giống hệt) vẫn bắn nhầm 10 claim đúng và
  chỉ nhận 60/598. E-match bắn nhầm 0/3.984 — đây là cơ chế "không mất
  nghiệm đạt được" ở quy mô lab: prune bằng chứng chỉ sound thì không cắt
  nhầm, prune bằng tương tự thì cắt cả claim đúng.
- **Sửa lỗi phải phân biệt "sai công thức" với "sai giá trị".** Lưới 512 điểm
  mỗi schema: `(a+b)²=a²+b²` đúng tình cờ 120/512 (khi a=0 hoặc b=0),
  `a(b+c)=ab+c` 120/512 (c=0 hoặc a=1), `a+a=a²` 128/512 (a∈{0,2}),
  `ab+ac=a+b+c` chỉ 25/512. Phần còn lại repair cho phần dư 0 exact; lỗi tối
  đa trên lưới 8–18 tuỳ schema.
- **Luật chia thiếu điều kiện phụ sai ở miền xác định, không sai ở giá trị.**
  Thêm `cancel`+`selfdiv` không guard gộp 6 cặp biểu thức: 0 cặp lệch giá
  trị ở nơi cả hai xác định, nhưng 6/6 cặp lệch tính xác định (ví dụ
  `(a·b)/b` không xác định tại b=0 còn `a` thì có) — prune theo đó sẽ cắt
  nghiệm tại đúng điểm biên. Guard b≠0 chỉ còn gộp 2 cặp và hết sai; guard
  a,b≠0 gộp đủ 6 cặp, 0 sai trên miền đã guard.
- **Chuyển họ bài toán cần đổi tên biến tường minh; điều kiện phụ không
  chuyển theo.** Schema `rate·(t1+t2) = rate·t1+t2` ở họ speed/flow/work:
  khớp cú pháp trượt cả 3, tương tự token chỉ 1/4, e-match sau đổi tên biến
  đúng cả 3. Nhưng "cộng thời gian" đúng 36/36 cho việc tuần tự mà sai
  36/36 cho việc song song (thời gian đúng là nghịch đảo cộng nghịch đảo),
  ước lượng thừa tối đa 169/12 ≈ 14,08 lần trên lưới — schema mang theo
  được cấu trúc đại số, không mang theo điều kiện áp dụng.
- **Lỗi ở bước muộn đắt hơn lỗi ở bước sớm.** Chuỗi 6 bước `x←x+c`, một bước
  nhân thay vì cộng: lỗi cuối trung bình tăng đơn điệu theo vị trí bước sai,
  79/64 ở bước đầu → 695/64 ở bước cuối (lưới 16 điểm), vì lượng tích luỹ
  càng lớn thì phép nhân sai càng khuếch đại. Repair ngay tại bước sai chặn
  được toàn bộ phần khuếch đại này; repair ở cuối chỉ sửa được giá trị cuối.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test, ~3 giây
python3 -m benchmarks.bench             # 10 bảng, ~33 giây
```

## Giới hạn

Schema ở đây là claim cụ thể với biến cố định a/b/c, chưa phải pattern có
biến schema + điều kiện phụ và e-matching tìm phép thế như hệ thống thật.
Biến thể sinh từ chính các luật bão hoà dùng để khớp, nên recall 100% của
e-match một phần là hệ quả thiết kế — phần không tầm thường là so sánh với
cú pháp/tương tự trên cùng tập biến thể và 0 lần bắn nhầm trên claim đúng.
Census size ≤5; biểu thức lớn hơn cần bão hoà có trần node và extraction
theo chi phí thật.

## English summary

Exact-census lab for e-graph mistake matching inspired by the Cognate
abstract (arXiv:2612.38348; abstract only, authors' numbers not reproduced).
A union-find/hash-consing e-graph saturated with sound rewrite rules
recognizes all 598 equivalence-rewritten variants of four wrong-claim
schemas (syntax: 0/539 at two rewrite steps; token similarity: 427/539)
with zero false fires on 3,984 correct claims, while no similarity
threshold separates positives from negatives (even threshold 1 false-fires
10). Full sound saturation is complete on the size≤5 census with identity
leaves but only 76.27% without them; unguarded division cancellation is
unsound purely through definedness (6/6 merged pairs), and guarded
cancellation is clean. Repair certificates are exact, with accidental
correctness of wrong formulas counted on parameter grids. Standard library
only; 20 tests, 10 benchmark tables.

## Giấy phép

MIT — xem `LICENSE`.
