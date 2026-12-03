# Báo cáo Day 19 · Active learning

Báo cáo sử dụng nhãn và kết quả đã lưu của baseline, round0, round1 và round2. Các lỗi nhãn nhận diện khi rà soát sau huấn luyện được ghi ở mục 5 để làm rõ giới hạn của phép đo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (giữ cố định cho `baseline`, `round0`, `round1`, `round2` với cấu hình `imgsz=640`, `epochs=50`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): Bộ test gồm **30 ảnh** (từ 3 đoạn ghi `R04`, `R05`, `R06`), tổng cộng **102 box**: `car` = **82**, `truck` = **6**, `pedestrian` = **14** (trong đó có 4 ảnh không có box nào: `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Chạy lệnh `python tools/al.py init --seed 42` để gợi ý 20 ảnh từ `data/pool/images/` và giữ nguyên danh sách trong `selections/round0.txt`. Cách chọn này giúp 20 ảnh đầu được phân bố đều trên tất cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây, tránh dồn vào một cảnh giống nhau ở vòng khởi đầu. Tổng số box gán ở vòng 0 là **45 box** (`car`: 37, `truck`: 2, `pedestrian`: 6).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  - Xe nhà di động cỡ lớn (RV/camper) không nằm trong mô tả ba lớp nên bỏ qua, không gán vào `car` hay `truck` (ví dụ hai xe RV trong `d19_272.jpg`).
  - Xe van trắng khi bị che một phần hoặc không nhìn rõ cửa kính dọc thân được gán thống nhất về `car` theo quy ước khi không rõ của guideline (ví dụ `d19_024.jpg`, `d19_084.jpg`).
  - Xe ở xa chỉ được gán khi đạt đủ ngưỡng chiều cao 16 px trên ảnh gốc 480 × 300; các xe thấp hơn ngưỡng hoặc quá mờ được bỏ qua (ví dụ `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.574 | 0.776 | 0.745 | 0.760 | 0.855 | 0.240 | 0.628 |
| round0 | 20 | 0.458 | 0.823 | 0.775 | 0.798 | 0.858 | 0.000 | 0.514 |
| round1 | 35 | 0.584 | 0.804 | 0.804 | 0.804 | 0.865 | 0.250 | 0.636 |
| round2 | 50 | 0.511 | 0.782 | 0.775 | 0.778 | 0.892 | 0.083 | 0.557 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Precision, Recall, F1 và các số TP/FP/FN được tính ở ngưỡng confidence 0,25. AP50 sử dụng cả dự đoán confidence thấp hơn ngưỡng đó, nên `AP50 truck = 0,083` ở round2 vẫn có thể đi cùng `TP = 0` ở ngưỡng 0,25. CSV và preview chỉ hiển thị dự đoán confidence từ 0,25; không dùng riêng hai tệp này để tính lại toàn bộ AP50.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 11 / 2 / 9 / 9 | `d19_276.jpg` (`uncertainty = 0.9375`), `d19_228.jpg` (`0.9301`), `d19_288.jpg` (`0.9087`). Trong `d19_276.jpg` và `d19_228.jpg`, giữa đường có rơ-moóc lồng lưới tối màu ngược sáng che một phần xe tải thùng ở xa (`truck`), khiến pre-label sinh box chồng lấn và nhầm giữa `car` với `truck`; trong `d19_288.jpg`, ánh nắng ngược chói và dãy xe đỗ san sát ở lề trái làm model tạo các box chồng nhau ở vùng độ tin cậy quanh 0,5. |
| round2 | 15 / 15 | 25 / 8 / 0 / 2 / 3 | `d19_188.jpg` (`uncertainty = 0.8983`), `d19_093.jpg` (`0.7743`), `d19_015.jpg` (`0.7308`). Trong `d19_188.jpg`, ánh sáng chiều tà ngược sáng khiến các xe đỗ nhỏ ở mép phải bị bỏ sót hoặc cắt cụt; trong `d19_093.jpg`, xe buýt dài ở làn phải (đối tượng phải bỏ) bị model dự đoán nhầm thành `car` với độ tin cậy trung bình; trong `d19_015.jpg`, hai người đi bộ trên vỉa hè nằm trong bóng râm đậm nên độ tương phản thấp. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**:
  - `baseline` (0 ảnh train, trọng số COCO) đạt **mAP50 = 0,574** (`AP50 car = 0,855`, `AP50 truck = 0,240`, `AP50 pedestrian = 0,628`), với **12 FP** ở lớp `truck` theo bộ test đã chốt. Không thể quy toàn bộ 12 FP cho khác biệt quy ước về pickup: tại `d19_253.jpg`, baseline dự đoán xe tải Penske là `truck` với `conf = 0,7623`, phù hợp với vật trong ảnh, nhưng nhãn test đang ghi `pedestrian`. Vì vậy, một phần lỗi đo được còn chịu ảnh hưởng của sai nhãn test; khác biệt quy ước COCO/lab và sai dự đoán thực sự cần được xét theo từng ảnh.
  - Ở `round0` (20 ảnh, 45 box), `Precision` chung tăng (`0,776 → 0,823`) và `AP50 car` tăng nhẹ (`0,855 → 0,858`, FN `car` giảm từ 16 xuống 8), nhưng `AP50 truck` tụt xuống `0,000` (`TP = 0, FN = 6`) và `AP50 pedestrian` giảm xuống `0,514`, khiến **mAP50 giảm còn 0,458**. Tập nhãn vòng này chỉ ghi nhận 2 box `truck` và 6 box `pedestrian`; số mẫu ít và các lỗi nhãn nêu ở mục 5 là những nguyên nhân có thể góp phần vào sự suy giảm, chưa được tách riêng bằng thí nghiệm đối chứng.
  - Ở `round1` (35 ảnh, 121 box sau khi thêm 76 box từ 15 ảnh giàu vật thể), model đạt kết quả cao nhất: **mAP50 = 0,584** (vượt baseline `+0,010`), **F1 = 0,804** (`P = 0,804`, `R = 0,804`). Cả ba lớp đều vượt nhẹ baseline: `car = 0,865`, `truck = 0,250` (`TP = 1, FP = 0`), `pedestrian = 0,636`.
  - Ở `round2` (50 ảnh, 156 box), `AP50 car` tiếp tục tăng lên **0,892**, nhưng `truck` giảm về **0,083** (`TP = 0, FN = 6`) và `pedestrian` về **0,557**, làm **mAP50 giảm xuống 0,511**.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**:
  - **Cải thiện nhiều nhất:** `car` (`0,855 → 0,858 → 0,865 → 0,892`, tăng `+0,037` so với baseline; FN giảm một nửa từ `16` còn `8`). Trong các tệp nhãn đã lưu, `car` chiếm **136 / 156 box**, tương đương 87,2% tổng box qua 3 vòng: 37 ở `round0`, 69 ở `round1`, 30 ở `round2`. Số mẫu lớn hơn và sự đa dạng tình huống là giả thuyết giải thích khả năng thích nghi khi train đầu phát hiện (`freeze=23`); một lượt chạy chưa đủ để khẳng định quan hệ nhân quả.
  - **Kém nhất:** `truck` (`0,240 → 0,000 → 0,250 → 0,083`, `round2` có `TP = 0, FN = 6`). Các tệp nhãn của 50 ảnh train chỉ ghi nhận **5 box `truck`** (2 ở `round0`, 3 ở `round1`, **0 ở `round2`**), trong đó 4/5 box (`d19_047.jpg`, `d19_228.jpg`, `d19_229.jpg`, `d19_276.jpg`) là cùng một chiếc xe tải trắng ở xa trong đoạn ghi `R07`. Đây là số lượng theo nhãn hiện tại, không phải tổng số xe tải thực tế trong ảnh: xe tải ở `d19_234.jpg` và `d19_249.jpg` bị gán nhầm thành `car`. Tôi giả thuyết rằng mẫu `truck` ít, kém đa dạng và lỗi nhãn train cùng góp phần làm model nhầm xe tải thành `car`; chưa có thí nghiệm để xác định riêng ảnh hưởng của từng yếu tố.
- **Lỗi theo ID ảnh** (đối chiếu `results/round2/test_predictions.csv`, `results/round2/preview.jpg` và `labels/test.xml` ở vòng cuối `round2`, tổng `FN = 23`, `FP = 22`):
  - **Ví dụ bỏ sót (FN):** Trong `d19_145.jpg`, model bỏ sót chiếc xe con trắng ở xa phía bên trái (`[164, 154, 185, 170]`, kích thước `21 × 16` px, không có dự đoán nào đạt `conf >= 0,25`); tương tự trong `d19_266.jpg`, model bỏ sót hai người đi bộ cạnh cốp xe tối màu (`[280, 145, 302, 189]` đang cúi người và `[313, 135, 322, 161]` bị che khuất một phần). Ngoài ra toàn bộ 6 `truck` trong test đều bị bỏ sót ở lớp `truck` (như `d19_070.jpg` `[327, 116, 480, 192]` và `d19_272.jpg` `[149, 115, 222, 189]` bị model dự đoán nhầm nhãn thành `car` với `conf = 0,68` và `0,66`). *Giả thuyết:* vật thể nhỏ sát ngưỡng 16 px bị mất chi tiết khi thu phóng, người ở tư thế cúi/bị che ít gặp trong 15 box `pedestrian` train, và mất cân bằng lớp làm xe tải bị gán sang `car`.
  - **Ví dụ nhận nhầm (FP):** Trong `d19_253.jpg`, model dự đoán `pedestrian` (`conf = 0,49`) tại `[440.7, 122.8, 464.9, 182.3]` cho một **người đang ngồi đạp xe đạp** ở mép phải ảnh (theo guideline phải bỏ qua); trong `d19_184.jpg`, model dự đoán `car` (`conf = 0,33`) tại `[1.0, 130.0, 25.0, 173.0]` cho **góc đuôi xe buýt trắng** bị cắt ở mép trái ảnh. *Giả thuyết:* dáng phần thân trên của người đi xe đạp rất giống người đi bộ trong khi tập train thiếu mẫu âm tương tự, còn phần đuôi xe buýt bị cắt hẹp dễ bị nhận nhầm là thân xe con/van.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**:
  - Vòng 0 lấy ngẫu nhiên đều qua 7 đoạn ghi (`R01–R03`, `R07–R09`, `R10`) với mật độ thưa (45 box / 20 ảnh, trung bình **2,25 box/ảnh**).
  - Vòng 1 và vòng 2 do active learning chọn lại tập trung vào các đoạn có mật độ xe cao, ngược sáng, bóng râm hoặc nhiều vật thể gây nhiễu: `round1` dồn 10/15 ảnh vào `R07` (6 ảnh) và `R08` (4 ảnh) với **76 box / 15 ảnh** (trung bình ~5,07 box/ảnh); `round2` dồn 10/15 ảnh vào `R03` (6 ảnh) và `R08` (4 ảnh) với nhiều cảnh chiều tà, xe buýt và bóng râm. Điều này giúp tăng nhanh mẫu `car` khó nhưng không đảm bảo bổ sung các lớp hiếm (`truck`, `pedestrian`) khi mô hình ít sinh dự đoán có độ bất định cao ở các lớp này.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**:
  - Bộ test chỉ lấy từ 3 đoạn ghi (`R04`, `R05`, `R06`) với quy mô nhỏ nên các lớp thiểu số có mẫu rất ít (`truck` = 6 box, `pedestrian` = 14 box theo nhãn đã chốt). Chỉ một vài dự đoán khác nhau cũng có thể làm AP50 biến động đáng kể. Các ảnh cùng đoạn ghi còn có tương quan về bối cảnh, nên kết quả chưa đại diện cho mọi tuyến đường, thời tiết hoặc góc nhìn.
  - Một số nhãn test có lỗi lớp hoặc box chưa sát, gây FP/FN không hoàn toàn phản ánh sai dự đoán thực sự. Các trường hợp nhận diện khi rà soát sau huấn luyện được liệt kê dưới đây. Giữ nguyên `labels/test.xml` và `labels/test.sha256` đã chốt trước khi đo để bảo toàn phép so sánh; không điều chỉnh nhãn test hay số liệu sau khi xem kết quả.

| Tập nhãn | ID ảnh | Tọa độ box `[x1, y1, x2, y2]` | Hạn chế quan sát được |
|---|---|---|---|
| test | `d19_042.jpg` | `[385, 135, 394, 165]` | Box bao người bên phải đường nhưng nhãn đang là `car`. |
| test | `d19_253.jpg` | `[103, 128, 141, 169]` | Box bao xe tải Penske nhưng nhãn đang là `pedestrian`. |
| test | `d19_280.jpg` | `[46, 152, 65, 211]` | Box chỉ bao một phần chiếc SUV sát mép trái, chưa ôm đủ phần nhìn thấy. |
| round0 | `d19_116.jpg` | `[342, 142, 351, 166]` | Box bao người nhưng nhãn đang là `car`. |
| round0 | `d19_156.jpg` | `[235, 142, 255, 158]` | Box bao xe con phía trước nhưng nhãn đang là `pedestrian`. |
| round0 | `d19_234.jpg` | `[212, 117, 245, 155]` | Xe tải thùng đang được gán nhãn `car`. |
| round0 | `d19_249.jpg` | `[300, 93, 366, 179]` | Xe tải giao hàng có thùng đang được gán nhãn `car`. |

- **Ảnh hưởng của chất lượng nhãn train:** Các nhãn round0 ở bảng trên đã được dùng trong cả ba lượt train tích lũy. Bản nộp giữ nguyên chúng để khớp mã băm nhãn train và model của những lượt đã chạy. Nếu sửa nhãn train, cần chạy lại từ round0, nhận danh sách và pre-label mới cho các vòng sau rồi lặp lại quy trình; không thể chỉ sửa XML và giữ nguyên kết quả cũ.
- **Giới hạn diễn giải active learning:** `round1` cao hơn baseline khoảng 0,010 mAP50, trong khi `round2` thấp hơn baseline khoảng 0,063 dù `AP50 car` tiếp tục tăng. mAP50 lấy trung bình đều ba lớp nên biến động của `truck` tác động lớn đến chỉ số chung. Chưa có nhánh chọn ngẫu nhiên với cùng ngân sách gán nhãn và chưa chạy nhiều seed để ước lượng biến động; vì vậy không kết luận active learning luôn tốt hơn chọn ngẫu nhiên hoặc thêm ảnh luôn làm model tốt hơn.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**:
  - Tôi dừng ở **`round2`** (tổng 50 ảnh train) vì đã hoàn thành đầy đủ hai vòng active learning chính của bài lab (`round3` là tự chọn), đã xuất bảng tổng hợp `results/summary.md` và lưu `models/final.pt` từ kết quả `round2`, giữ nguyên `selections/round3.txt` và `prelabels/round3.xml` kèm trong repo.
  - Nếu có thêm hai giờ, ưu tiên rà soát và sửa nhãn train rồi chạy lại các vòng bị ảnh hưởng theo đúng chuỗi phụ thuộc. Nếu tiếp tục round3 trong quy trình lab, dùng nguyên 15 ảnh ở `selections/round3.txt` cùng pre-label tương ứng, không tự ghép thêm ảnh vào danh sách model chọn. Việc bổ sung mẫu `truck` từ các đoạn khác hoặc chọn mẫu cân bằng lớp sẽ là thí nghiệm riêng sau lab, có một nhánh chọn ngẫu nhiên với cùng ngân sách để đối chiếu. Một tập validation riêng tách theo `recording` trong pool có thể dùng để thử cấu hình; bộ test đã chốt không dùng để chọn cấu hình.
