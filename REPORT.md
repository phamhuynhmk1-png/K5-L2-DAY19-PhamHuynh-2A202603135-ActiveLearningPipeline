# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO), dùng cho mọi vòng. Cấu hình train giữ nguyên: 50 epoch, ảnh 640, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng 96 box: `car` 79, `truck` 7, `pedestrian` 10. Test được commit chốt (`Chot bo test`, SHA-256 `e679018d0da6eb64171462e72ce7265979e1df90c3a614e513eb9ee633f9711d`) trước khi chạy baseline.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng danh sách do `al.py init --seed 42` gợi ý, giữ nguyên không đổi. Công cụ lấy xoay vòng qua các đoạn ghi nên 20 ảnh trải đều 7 đoạn (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh), các ảnh cùng đoạn cách nhau ≥ 3 giây. Lý do: tập train đầu tiên nên phủ nhiều bối cảnh (ánh sáng, đường phố, mật độ xe) để model khởi đầu không bị lệch về một đoạn ghi. Nhãn vòng 0 sau khi gán: `car` 38, `truck` 5, `pedestrian` 8.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - `d19_007`, `d19_047` (vòng 0): xe lắp lồng lưới cao hơn cabin, nhìn từ sau thấy lưng cabin sau lớp lưới → `truck`, box ôm cả lồng lưới tới đáy bánh xe. Ban đầu tôi cân nhắc đây là rơ-moóc, nhưng phần tối ở nửa dưới lồng lưới là cabin nên không phải rơ-moóc.
  - `d19_007`, `d19_047`: cùng một chiếc SUV trắng nhỏ xuất hiện ở hai ảnh → thống nhất `car` ở cả hai (đã sửa một lần gán nhầm `truck` ở `d19_047` trước khi import).
  - Vòng 2: pickup hoặc xe tải nhỏ lắp thùng kín có cửa sau hai cánh, cao hơn hẳn cabin → `truck` (theo mục "box truck" và "pickup đã lắp thùng chuyên dụng cao hơn cabin"), box ôm cả thùng và cabin.
  - Box vẽ ra mà editor báo dưới 16 px: phóng to kéo sát mép vật trước; nếu đã sát mà vẫn dưới 16 px thì xóa, không nới box để vượt ngưỡng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.573 | 0.765 | 0.781 | 0.773 | 0.851 | 0.176 | 0.692 |
| round0 | 20 | 0.577 | 0.798 | 0.823 | 0.810 | 0.902 | 0.429 | 0.401 |
| round1 | 35 | 0.638 | 0.774 | 0.854 | 0.812 | 0.885 | 0.456 | 0.571 |
| round2 | 50 | 0.679 | 0.814 | 0.865 | 0.838 | 0.921 | 0.492 | 0.625 |

TP / FP / FN theo lớp (từ `metrics.json`, ngưỡng độ tin cậy 0,25):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 65 / 10 / 14 | 4 / 11 / 3 | 6 / 2 / 4 |
| round0 | 70 / 9 / 9 | 4 / 4 / 3 | 5 / 7 / 5 |
| round1 | 73 / 15 / 6 | 3 / 3 / 4 | 6 / 6 / 4 |
| round2 | 73 / 13 / 6 | 3 / 2 / 4 | 7 / 4 / 3 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 45 / 14 / 1 / 14 / 12 | `d19_060` (điểm bất định 0,95, cao nhất): cùng chiếc xe lồng lưới như vòng 0 cạnh một pickup trắng; model đưa ra box `car` và `truck` chồng lên cùng một vật nên phân vân giữa hai lớp. `d19_085` (0,92): một người đi bộ đứng sát cột đèn và nhiều xe nhỏ ở xa, box nhỏ cho độ tin cậy gần 0,5. |
| round2 | 15 / 15 | 51 / 1 / 0 / 4 / 2 | `d19_107` (0,81): ảnh ngược nắng chiều, xe tối gần như hòa vào bóng. `d19_088` (0,71): đường rộng với nhiều xe nhỏ ở xa gần ngưỡng 16 px, model không chắc có phải xe hay không. |

Ở cả hai vòng tôi đều ẩn box và rà lại toàn bộ ảnh trước khi duyệt. Nhãn sau khi soát: round1 `car` 62, `truck` 9, `pedestrian` 3; round2 `car` 49, `truck` 1, `pedestrian` 6. Số box phải sửa (chỉnh + đổi lớp + thêm + xóa) giảm từ 41 ở round1 xuống 7 ở round2, cho thấy pre-label của model round1 đã sát nhãn của tôi hơn nhiều so với model round0.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0,573 (baseline) lên 0,679 (round2), +0,106. `car` tăng 0,851 → 0,921 (FN giảm 14 → 6). `truck` tăng mạnh nhất 0,176 → 0,492, chủ yếu do FP giảm 11 → 2: COCO coi pickup là truck, trong khi guideline xếp pickup thùng thấp vào `car`; sau khi học nhãn của tôi, model bỏ được phần lớn các nhận nhầm này. `pedestrian` là lớp duy nhất vẫn thấp hơn baseline (0,692 → 0,625).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** Cải thiện nhiều nhất là `truck` (+0,316 AP50), do quy ước lớp của bài khác với COCO và nhãn của tôi sửa lại định nghĩa đó. Kém nhất về giá trị tuyệt đối vẫn là `truck` (0,492): toàn bộ tập train chỉ có 15 box truck (5 + 9 + 1) và test chỉ có 7 box, nên chỉ cần sai 1 box là AP thay đổi rất lớn. `pedestrian` tụt mạnh ở round0 (0,692 → 0,401, FP 2 → 7) vì chỉ có 8 box người để học, rồi hồi lại dần ở round1, round2 nhưng chưa vượt baseline; tổng cả ba vòng chỉ có 17 box pedestrian, quá ít để vượt kiến thức sẵn có của COCO.
- **Lỗi theo ID ảnh (model round2):**
  - *Nhận nhầm:* `d19_253`, xe tải thùng Penske bị đoán là `car` với độ tin cậy 0,90 (box trùng vị trí, IoU 0,93, nhưng sai lớp). Tương tự `d19_024`, xe tải bên phải bị đoán `car` 0,85 (IoU 0,95). Giả thuyết: tập train lệch mạnh về `car` (149 box car so với 15 box truck), nên với xe thùng nhìn từ phía sau model nghiêng về lớp đa số. Ở `d19_084`, model đoán hai xe buýt/shuttle là `pedestrian` (0,80 và 0,77): xe buýt không thuộc lớp nào, đã bị loại khỏi nhãn train, và backbone bị đóng băng nên đầu phát hiện gán nó vào lớp gần nhất.
  - *Bỏ sót:* `d19_037`, pickup trắng có giá chở đồ chụp ngang, box cao 85 px nhưng không được phát hiện. Giả thuyết: góc nhìn ngang toàn thân hiếm gặp trong tập train (phần lớn là đuôi xe phía trước), và pickup có giá nằm lưng chừng giữa `car` và `truck` nên độ tin cậy của cả hai lớp đều dưới 0,25. `d19_266`, hai người đứng cạnh SUV đang dỡ đồ bị bỏ sót: người đứng sát xe, trong vùng tối, và lớp `pedestrian` có rất ít mẫu train. `d19_253` còn bỏ sót một người đi bộ chỉ rộng 6 px.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 trải đều 7 đoạn ghi, trung bình 2,6 box/ảnh. Ảnh model chọn đông vật hơn (round1 4,9 box/ảnh, round2 3,7 box/ảnh) và tập trung hơn: round1 chỉ đến từ 4 đoạn ghi, riêng R07 chiếm 6/15 ảnh. Đó là các cảnh khó: car và truck lẫn nhau, nhiều xe nhỏ ở xa, ngược sáng, người đứng gần cột đèn. Ảnh model chọn cũng chứa nhiều lỗi của chính model (round1 có 14 vật bị sót và 12 box thừa trên 15 ảnh), tức là mỗi ảnh gán thêm sửa đúng chỗ model đang sai. Nhược điểm: model chọn rất ít ảnh có người đi bộ (round1 chỉ 3 box pedestrian), nên lớp yếu nhất lại ít được bổ sung.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Test chỉ có 96 box và đến từ R04, R05, R06, là các đoạn không có trong pool train, nên kết quả đo khả năng tổng quát sang đoạn ghi mới nhưng chỉ đại diện cho ba bối cảnh đó. Với `truck` (7 box) và `pedestrian` (10 box), một box đúng hay sai làm AP50 dao động khoảng 0,1, nên các thay đổi nhỏ như `car` giảm 0,902 → 0,885 ở round1 có thể chỉ là nhiễu. Mỗi vòng chỉ train một lần với một seed, không có khoảng tin cậy. Ngoài ra, khi soát lỗi tôi phát hiện một nhãn test sai guideline: ở `d19_084` tôi đã gán xe shuttle trắng bên trái là `car`, trong khi guideline yêu cầu bỏ xe shuttle cỡ lớn. Tôi giữ nguyên test vì đã chốt trước khi train; lỗi này làm `car` của mọi phase có thêm 1 FN và hạ nhẹ recall `car`, nhưng ảnh hưởng như nhau tới tất cả các vòng nên không làm sai thứ tự so sánh.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng sau round2 (50 ảnh train) vì đã đủ các vòng bắt buộc trong thời gian lab; model round2 đã sinh `selections/round3.txt` và `prelabels/round3.xml` nhưng tôi không gán vòng 3. Nếu có thêm hai giờ, tôi sẽ: (1) làm vòng 3 và theo dõi xem mAP còn tăng hay đã bão hòa; (2) bổ sung có chủ đích ảnh có `truck` và `pedestrian` để giảm mất cân bằng lớp, vì tiêu chí bất định thuần túy chọn ít ảnh có người; (3) chạy lại mỗi vòng với vài seed để biết mức dao động thật của mAP trước khi kết luận.
