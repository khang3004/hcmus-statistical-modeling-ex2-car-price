# Dự đoán giá xe hơi tại thị trường Hoa Kỳ cho Geely-Auto

Mã nguồn và báo cáo PDF (LaTeX + TikZ): [https://github.com/khang3004/hcmus-statistical-modeling-ex2-car-price](https://github.com/khang3004/hcmus-statistical-modeling-ex2-car-price)

Tóm tắt kết quả chính cho quyết định định giá và thiết kế sản phẩm:

| Hạng mục | Kết quả kiểm chứng | Ghi chú thực thi |
|---|---|---|
| Dữ liệu và chia tập | 205 xe, 0 giá trị thiếu, 197 nhóm đặc trưng `X` tách biệt | 164 training (80%), 41 validation (20%), không trùng `X` giữa hai tập |
| Mô hình OLS giải thích (Yêu cầu 3-6) | Selected OLS (`tier_factor_8`, raw, AIC, 17 biến / 27 tham số) | CV RMSE \$2,229; Holdout RMSE \$2,658 (`R2 = 0.874`); trượt cả 3 kiểm định giả định cổ điển |
| Mô hình cải tiến tốt nhất (Yêu cầu 7) | Leak-Free Ensemble (40% Hierarchical LME + 30% GAM-Gamma + 30% RF-Physics) | CV RMSE \$1,917 (`-14.0%` so với OLS); Holdout RMSE \$2,365 (`R2 = 0.900`, xếp hạng #1/10) |
| Mô hình giải thích sửa giả định (Yêu cầu 7) | Hierarchical LME (`log(price) ~ log(X) + 1|carCompany`, không hardcode tier) | Vượt cả 3 kiểm định (`SW p = 0.57`, `Hetero p = 0.19`, `RESET p = 0.37`); Holdout MAE thấp nhất (\$1,499) |
| Khoảng dự báo 95% | OOF Log-Conformal PI so với Parametric Raw OLS PI | Độ phủ CV tăng từ 91.5% lên 95.7%; độ phủ holdout 92.7% (38/41) với bề rộng trung vị hẹp hơn 28.9% (\$5,032 vs \$7,080) |

## 1. Khám phá dữ liệu và tiền xử lý

Script tiền xử lý [00_preprocess.py](00_preprocess.py) làm sạch `data/Car_Price.xls` (205 dòng, 26 cột, định dạng CSV) thành `data/data_clean.csv` (205 dòng, 25 cột, 0 giá trị thiếu):

1. Loại bỏ `car_ID` khỏi danh sách biến dự báo (chỉ giữ lại làm khóa đối chiếu hồ sơ trong `results/split_manifest.csv`).
2. Tách hãng xe `carCompany` từ từ đầu tiên của `CarName`, chuyển chữ thường và gộp 6 lỗi chính tả (`maxda` thành `mazda`, `porcshce` thành `porsche`, `toyouta` thành `toyota`, `vokswagen` và `vw` thành `volkswagen`, `alfa-romero` thành `alfa-romeo`), thu gọn từ 28 nhãn thô về đúng 22 hãng.
3. Chuyển `doornumber` và `cylindernumber` từ chữ (`two`, `four`, `six`...) sang số nguyên.
4. Giữ nguyên các mức hiếm ở bước làm sạch, để việc gộp nhóm (`min_count = 1, 5, 8`) chỉ học bên trong từng fold huấn luyện nhằm tránh rò rỉ dữ liệu.

Phân tích khám phá trên riêng tập huấn luyện (`n = 164`) cho thấy 4 đặc điểm chi phối toàn bộ thiết kế mô hình:

1. Biến mục tiêu `price` lệch phải mạnh (trung vị \$10,647, trung bình \$13,382, biên độ \$5,151 đến \$45,400), trong khi `log(price)` đối xứng hơn nhiều.
2. Bốn biến kỹ thuật lõi (`enginesize`, `curbweight`, `horsepower`, `carwidth`) tương quan dương rất chặt với `price` (`r = 0.75` đến `0.88`) và gắn liền với nhóm kích thước khung gầm (`carlength`, `wheelbase`), báo hiệu đa cộng tuyến nghiêm trọng nếu chạy hồi quy tuyến tính thô.
3. Biến `fueltype` và `compressionratio` gần như tách đôi tuyệt đối: toàn bộ xe diesel có tỉ số nén 21.0 đến 23.0, còn xe xăng nằm trong 7.0 đến 11.5.
4. Dữ liệu có 8 cặp xe giống hệt nhau trên toàn bộ 24 biến dự báo nhưng giá bán chênh từ \$900 đến \$3,300 (ví dụ Jaguar `car_ID` 48 và 49 chênh \$3,300; Alfa Romeo `car_ID` 1 và 2 chênh \$3,005). Phần chênh lệch này xuất phát từ trang bị nội thất/trim không có trong bảng dữ liệu.

![Phân phối giá xe trên thang gốc và thang log](figures/price_distribution.png)

![Ma trận tương quan Pearson các biến liên tục trên tập huấn luyện](figures/numeric_correlations.png)

![Trung vị giá và cỡ mẫu của 22 hãng xe trên tập huấn luyện](figures/brand_distribution.png)

## 2. Chia dữ liệu 80/20 không rò rỉ

Thay vì chia ngẫu nhiên theo dòng (dễ đẩy một xe của cặp trùng `X` sang training và xe còn lại sang validation), `R/data.R` gán 205 xe vào 197 nhóm `predictor_groups` theo bộ 24 biến `X`, sau đó chia phân tầng theo 5 nhóm ngũ phân vị của giá trung vị từng nhóm (`seed = 2026`):

1. Tập huấn luyện (training): 164 xe (80.0%), dùng cho toàn bộ EDA, lựa chọn mô hình, tinh chỉnh siêu tham số và hiệu chỉnh khoảng dự báo.
2. Tập kiểm tra (validation holdout): 41 xe (20.0%), giữ khóa hoàn toàn trong giai đoạn chọn mô hình và chỉ mở một lần ở bước đánh giá cuối.
3. Kiểm định chéo (CV): 5-fold lặp 3 lần (15 fold, tổng 492 lượt đánh giá out-of-fold) cũng tuân thủ tách nhóm `predictor_groups`.
4. Kiểm định khởi đầu lạnh theo hãng (LOBO-CV): 5 fold giữ trọn vẹn các hãng xe ra ngoài tập huấn luyện để mô phỏng tình huống thực tế của Geely-Auto khi gia nhập thị trường Mỹ với thương hiệu hoàn toàn mới.

## 3. Chọn mô hình giải thích cho price

Script [01_model_selection.R](01_model_selection.R) so sánh lưới 18 cấu hình tiền xử lý (`company`, `tier`, `none` x `cylindernumber` số/factor x ngưỡng gộp mức hiếm `1, 5, 8`) qua 5 họ mô hình trên cùng 15 fold CV:

| Họ mô hình (Baseline CV) | Cấu hình thắng | Thang Y | CV RMSE (USD) | CV MAE (USD) | CV R2 | Độ phức tạp |
|---|---|---|---:|---:|---:|---:|
| Elastic net (Ridge, `alpha = 0`) | `tier_factor_8` | log | 1,953 | 1,411 | 0.942 | 40 |
| Random forest (`mtry = 0.25, nodesize = 3`) | `tier_factor_5` | raw | 2,018 | 1,381 | 0.938 | 42 |
| Random forest không dùng hãng | `none_factor_5` | raw | 2,186 | 1,485 | 0.927 | 40 |
| Selected OLS (Forward group AIC) | `tier_factor_8` | raw | 2,229 | 1,593 | 0.924 | 18 (27 trên full train) |
| Engine-size OLS (1 biến đơn) | baseline | raw | 3,884 | 2,858 | 0.769 | 2 |
| Mean baseline | baseline | raw | 8,096 | 5,977 | -0.004 | 1 |

Trong nhóm OLS giải thích, quy tắc chọn mô hình ưu tiên dung sai 2% RMSE thực hành và chọn mô hình gọn nhất (`choose_ols`), chốt `Selected OLS | tier_factor_8 | raw | AIC`. Khi khớp trên đủ 164 xe huấn luyện, mô hình giữ 17 biến (27 tham số kể cả hệ số chặn), đạt `R2 = 0.9653`, `Adjusted R2 = 0.9588`, sai số chuẩn phần dư `sigma = $1,646`.

## 4. Kiểm tra các giả định của mô hình OLS

Kiểm tra trực tiếp trên tập huấn luyện (`n = 164`, xem `results/baseline_diagnostics.csv`, `results/baseline_gvif.csv`, `results/baseline_influence.csv`) cho thấy mô hình Baseline OLS vi phạm cả 3 giả định cổ điển ở mức ý nghĩa 5%:

| Kiểm định giả định | Thống kê | p-value | Kết luận ở mức 5% | Nguyên nhân gốc |
|---|---:|---:|---|---|
| Shapiro-Wilk (phân phối chuẩn phần dư) | 0.9829 | 0.0409 | Không đạt | Đuôi phải nặng ở nhóm xe sang (`Buick #75`, `Mazda #66`) |
| Breusch-Pagan (phương sai đồng nhất) | 42.89 | 0.0198 | Không đạt | Sai số giãn hình quạt theo mức giá (phương sai tăng mạnh ở xe >\$25,000) |
| Ramsey RESET (dạng hàm tuyến tính) | 11.68 | 0.000021 | Không đạt | Giá xe tăng theo quy luật nhân (multiplicative) theo khối lượng và dung tích máy |

Ngoài 3 kiểm định trên, chỉ số GVIF xác nhận đa cộng tuyến nghiêm trọng ở hai cụm biến:

1. Cụm nhiên liệu và tỉ số nén: `fueltype` có `GVIF = 89.25` (`adjusted_GVIF = 9.45`), `compressionratio` có `GVIF = 79.66` (`adjusted_GVIF = 8.93`).
2. Cụm kích thước và công suất: `enginesize` (`VIF = 30.45`), `curbweight` (`VIF = 22.39`), `horsepower` (`VIF = 14.56`), `carlength` (`VIF = 10.98`). Đa cộng tuyến khiến `horsepower` chuyển dấu âm (`-16.6`, `HC3 p = 0.379`) dù tương quan đơn trên tập huấn luyện với giá là `+0.83`.
3. Quan sát ảnh hưởng mạnh: 3 điểm có Cook's distance lớn nhất là `car_ID 75` (Buick \$45,400, Cook = 0.233, studentized = +3.51), `car_ID 18` (BMW \$36,880, Cook = 0.095) và `car_ID 50` (Jaguar V12 326 cu.in, leverage = 0.633). Tuy nhiên phân tích nhạy cảm bằng hồi quy bền vững `MASS::rlm` và thử bỏ 3 nhóm Cook cao nhất vẫn giữ nguyên dấu của các biến lõi (`enginesize`, `carwidth`, `curbweight`, `brand_tier`).

Vì phương sai sai số thay đổi, toàn bộ suy diễn thống kê cho Baseline OLS trong báo cáo này dùng sai số chuẩn bền vững HC3 (`sandwich::vcovHC`) và kiểm tra thêm sai số chuẩn gom cụm theo hãng (`vcovCL`).

![Biểu đồ chẩn đoán 4 ô của mô hình Baseline OLS](figures/ols_diagnostics.png)

![Khoảng cách Cook nhận diện các quan sát ảnh hưởng mạnh trên tập huấn luyện](figures/cooks_distance.png)

## 5. Đánh giá mô hình trên tập validation (41 xe giữ khóa)

Bảng tổng hợp dưới đây đặt toàn bộ mô hình Baseline (Yêu cầu 3-5) cạnh các mô hình cải tiến (Yêu cầu 7) trên cùng đúng 41 xe validation, kèm khoảng tin cậy 95% cluster-bootstrap (2,000 lần lặp theo `predictor_groups`):

| Hạng | Mô hình | Holdout RMSE (USD) | 95% CI RMSE | Holdout MAE (USD) | Holdout R2 | Holdout RMSLE |
|---:|---|---:|---|---:|---:|---:|
| 1 | Req 7: Leak-Free Ensemble (40/30/30) | 2,365 | [1,394, 3,308] | 1,508 | 0.900 | 0.146 |
| 2 | Req 7: Hierarchical LME (`1|carCompany`) | 2,385 | [1,363, 3,329] | 1,499 | 0.899 | 0.149 |
| 3 | Req 7: Hierarchical GAM-Gamma (`re`) | 2,385 | [1,432, 3,330] | 1,541 | 0.899 | 0.147 |
| 4 | Req 7: RF-Raw + Physics (Brand-Free) | 2,422 | [1,482, 3,350] | 1,561 | 0.895 | 0.149 |
| 5 | Req 7: RF-Raw + Physics (`carCompany`) | 2,457 | [1,502, 3,315] | 1,571 | 0.892 | 0.149 |
| 6 | Baseline: RF Champion (`tier_factor_5`) | 2,459 | [1,473, 3,338] | 1,563 | 0.892 | 0.152 |
| 7 | Baseline: Brand-Free RF (`none_factor_5`) | 2,503 | [1,535, 3,428] | 1,585 | 0.888 | 0.152 |
| 8 | Baseline: Primary OLS (`tier_factor_8`, raw) | 2,658 | [1,427, 3,831] | 1,616 | 0.874 | 0.173 |
| 9 | Req 7: Log-Log OLS (Diagnostic-Clean) | 2,753 | [1,586, 3,888] | 1,720 | 0.865 | 0.175 |
| 10 | Baseline: Ridge CV Champion (`tier_factor_8`, log) | 2,799 | [1,385, 4,268] | 1,623 | 0.860 | 0.164 |

Ba kết quả đáng chú ý khi mở khóa tập validation:

1. Baseline Ridge CV Champion (`tier_factor_8`, log) giảm phong độ mạnh nhất khi ra ngoài mẫu: từ \$1,953 trên CV tăng lên \$2,799 trên holdout (`+43%`). Lý do là phân tầng `brand_tier` hardcode và việc mũ hóa dự báo log trên đuôi cao gây dự báo thiếu mạnh ở nhóm xe sang.
2. Phân tích sai số theo 3 phân khúc giá trên holdout (`results/req7_holdout_segments.csv`) cho thấy sai số lớn nhất tập trung ở phân khúc giá cao (`n = 15`, MAE \$2,615 đến \$2,780, thiên lệch dự báo thấp từ -\$2,158 đến -\$2,522), chủ yếu do hai ca ngoại lệ hiếm: `car_ID 17` (BMW sedan 3,380 lb giá thực \$41,315, mọi mô hình chỉ dự báo \$28,130 đến \$31,788) và `car_ID 67` (Mazda sedan diesel 2,700 lb giá \$18,344, mọi mô hình dự báo \$10,579 đến \$11,586).
3. Ở phân khúc phổ thông (`n = 14`) và trung cấp (`n = 12`), các mô hình cải tiến cắt giảm MAE rất rõ: Hierarchical LME kéo MAE phân khúc phổ thông từ \$694 xuống \$536 (`-22.8%`), và Leak-Free Ensemble kéo MAE phân khúc trung cấp từ \$1,444 xuống \$1,052 (`-27.2%`).

![So sánh giá thực tế và giá dự báo trên 41 xe validation](figures/holdout_predictions.png)

## 6. Ý nghĩa mô hình, diễn giải và đề xuất cho Geely-Auto

Kết hợp kiểm định Wald bền vững HC3 của Baseline OLS (`results/baseline_term_evidence.csv`) với hệ số đàn hồi log-log và kiểm chứng 200 lần cluster-bootstrap của Hierarchical LME (`results/req7_bootstrap_stability.csv`) tách bạch đâu là đòn bẩy định giá thực sự và đâu là ảo giác do đa cộng tuyến:

1. Bốn biến cốt lõi có ổn định dấu 97.5% đến 100% và khoảng tin cậy bootstrap 95% loại trừ 0 hoàn toàn:
   - `carwidth` (chiều rộng thân xe): độ đàn hồi `+2.47` trên thang log (tăng 1% bề rộng, tương đương khoảng 0.65 inch, đi cùng mức giá cao hơn trung bình 2.5% khi giữ nguyên trọng lượng và hãng; trong OLS thô mỗi +1 inch ứng với `+$793`, `HC3 p = 0.0004`). Chiều rộng phản ánh phân khúc khung gầm (compact, midsize, full-size).
   - `curbweight` (trọng lượng không tải): độ đàn hồi `+1.02` (xe nặng hơn 10% có giá cao hơn khoảng 10.2%, ổn định 100%; trong OLS thô mỗi +100 lb ứng với `+$401`, `HC3 p = 0.031`).
   - `enginelocation = rear` (động cơ đặt sau, đặc trưng Porsche 911): tăng khoảng `+57%` giá (`+0.451` log, ổn định 100%; trong OLS thô `+$7,634`, `HC3 p = 0.007`).
   - `carbody`: so với sedan, wagon rẻ hơn khoảng `7.8%` (`-0.082` log, ổn định 99%) và hatchback rẻ hơn khoảng `4.9%` (`-0.050` log, ổn định 97.5%).
2. Nhóm tín hiệu kỹ thuật thứ cấp (ổn định dấu 90% đến 96%): tăng áp `turbo` (`+10.4%`), phun xăng đa điểm `mpfi` (`+7.3%`), vòng tua cực đại `peakrpm` (dương), và `stroke` (âm, động cơ hành trình ngắn thiên về hiệu năng có giá cao hơn).
3. Ảo giác đa cộng tuyến: sau khi kiểm soát trọng lượng (`curbweight`), chiều rộng (`carwidth`), dung tích máy (`enginesize`) và hãng xe, riêng `horsepower` (ổn định dấu chỉ 55%) và mức tiêu thụ nhiên liệu `fuel_gpm` (59%) không còn tạo ra chênh lệch giá độc lập. Nói cách khác, thị trường Mỹ định giá theo kích cỡ phân khúc khung gầm và đẳng cấp hệ truyền động, thay vì trả thêm riêng cho con số mã lực hay MPG trên giấy.
4. Quyền lực thương hiệu chiếm tới **62.6%** phương sai phần dư log-price sau khi cố định toàn bộ thông số vật lý (ICC từ `nlme::lme`, `sd_brand = 0.147`, `sd_residual = 0.114`).

Đề xuất chiến lược sản phẩm và định giá cho Geely-Auto khi vào thị trường Hoa Kỳ:

1. Định vị mở màn ở phân khúc sedan cỡ trung bản tăng áp (`Midsize Turbo Sedan`: rộng ~66.8 inch, nặng ~2,750 lb, động cơ 140 cu.in, phun xăng `mpfi`, tăng áp `turbo`). Phân khúc này tối ưu điểm rơi giá trị (MSRP mục tiêu \$13,856 nếu định vị thương hiệu giá trị hoặc \$15,573 ở vị thế trung tính), tránh cạnh tranh trực diện vào vùng thương hiệu chiếm 20-36% phụ phí như BMW hay Porsche.
2. Ưu tiên ngân sách thiết kế vào chiều rộng khung gầm (`carwidth`), độ hoàn thiện thân vỏ sedan và cấu hình `mpfi + turbo` thay vì chạy đua tăng mã lực thuần túy trên một khung gầm hẹp.
3. Không dùng kiểu dáng `hatchback` hay `wagon` làm sản phẩm chủ lực ở phân khúc trên \$14,000 vì thị trường Mỹ chiết khấu 5-8% so với sedan cùng cấu hình kỹ thuật.
4. Tách bài toán định giá thành hai tầng: giá sàn phần cứng (dự báo bằng mô hình brand-free hoặc LME ở mức `brand = 0`) cộng chiết khấu thâm nhập thị trường giai đoạn đầu (`-8%` đến `-12%`, tương đương chiến lược thâm nhập của Toyota/Subaru/Mitsubishi trong dữ liệu lịch sử).

## 7. Cải tiến nâng cao và kiểm chứng định lượng

Phần này giải quyết 5 điểm nghẽn cấu trúc của pipeline chuẩn, tuân thủ hai bất biến cứng: toàn bộ thiết kế và hiệu chỉnh đều đóng băng hoàn toàn trên 164 xe huấn luyện (khóa tuyệt đối 41 xe holdout cho tới lần chấm điểm duy nhất cuối cùng), và cả 5 mô hình dự báo/đa tầng chính của Yêu cầu 7 đều loại bỏ hoàn toàn biến `brand_tier` hardcode (riêng mô hình đối chứng `Log-Log OLS` giữ `brand_tier` để kiểm nghiệm trực tiếp tác dụng sửa giả định của phép biến đổi log-log so với Baseline OLS).

### 7.1 Chứng minh sàn nhiễu bất khả kháng (Aleatoric noise floor)

Từ 8 cặp xe trùng khớp 100% trên cả 24 biến dự báo trong tập huấn luyện (`results/req7_noise_floor_pairs.csv`), phương sai nội nhóm cho thấy sàn nhiễu ngẫu nhiên bất khả kháng là **\$1,393 RMSE** (tương đương **9.55% sai số tương đối theo thang log**). Không có mô hình nào chỉ dùng 24 biến này có thể vượt qua ranh giới đó một cách bền vững. Mức `CV RMSLE = 13.0%` và `Holdout RMSLE = 14.6%` của Leak-Free Ensemble chứng tỏ mô hình đã khai thác phần lớn tín hiệu có thể học được.

### 7.2 Khắc phục rò rỉ `brand_tier` và phân rã giá trị thương hiệu bằng Hierarchical LME

Trong pipeline chuẩn, `brand_tier()` phân nhóm thủ công 22 hãng thành `luxury`, `midrange`, `budget` dựa trên giá trung bình toàn tập (xếp `buick` vào `luxury` và `peugeot` vào `midrange`). Khi thay bằng mô hình hỗn hợp đa tầng `nlme::lme` với random intercept `(1 | carCompany)` học hoàn toàn trong từng fold trên thang log-log kèm chuẩn hóa vật lý (`comp_dev` tách tỉ số nén khỏi diesel/xăng):

1. Khắc phục triệt để cả 3 giả định thống kê bị trượt ở Yêu cầu 4: `Shapiro-Wilk p = 0.571`, `Heteroscedasticity p = 0.187`, `Nonlinearity (RESET) p = 0.374` (tương tự, bản `Log-Log OLS` gọn 15 tham số cũng đạt cả 3 kiểm định với `SW p = 0.931`, `BP p = 0.080`, `RESET p = 0.051` và `adjusted_GVIF` tối đa chỉ 3.59 so với 9.45 của Baseline OLS).
2. Phát hiện sai lệch nghiêm trọng của `brand_tier` cũ: giữ nguyên toàn bộ thông số kỹ thuật, `bmw` mang phụ phí thương hiệu tới **+36.2%**, `porsche` **+24.8%**, `buick` **+22.2%**, `jaguar` **+16.2%** (thấp hơn BMW nhiều vì phần lớn giá cao của Jaguar đến từ động cơ V12 326 cu.in và trọng lượng gần 4,000 lb), trong khi `peugeot` bị xếp nhầm vào `midrange` dù thực tế bán chiết khấu **-15.2%** so với xe cùng kích cỡ và thông số.

![Sửa lỗi phương sai và dạng hàm giữa Baseline Raw OLS và Hierarchical LME](figures/req7_diagnostics_repair.png)

![Phân rã giá trị thương hiệu thuần túy khi cố định toàn bộ thông số kỹ thuật](figures/req7_brand_equity.png)

### 7.3 Kết hợp đa họ mô hình không rò rỉ (Leak-Free Ensemble) và đánh giá trên CV, Holdout, LOBO-CV

Kết hợp trọng số cố định (không tối ưu trên holdout) của 3 họ mô hình bổ trợ nhau, hoàn toàn không dùng `brand_tier`: **40% Hierarchical LME** (hiệu chỉnh co cụm Empirical Bayes cho 22 hãng) + **30% Hierarchical GAM-Gamma** (`mgcv::gam`, hàm liên kết log, spline mượt cho `curbweight`, `enginesize`, `horsepower` và `s(carCompany, bs="re")`) + **30% Random Forest với tỉ số vật lý** (`power_to_weight`, `specific_output`):

1. Trên **5x3 Group-Aware CV (492 lượt đánh giá)**: Leak-Free Ensemble đạt **RMSE \$1,917, MAE \$1,324, R2 = 0.944, RMSLE = 0.130**, giảm **-\$312 RMSE (-14.0%)** và **-\$269 MAE (-16.9%)** so với Baseline OLS (\$2,229 / \$1,593), đồng thời vượt cả Baseline Ridge có hardcode `brand_tier` (\$1,953 / \$1,411).
2. Trên **41 xe Validation Holdout giữ khóa**: 5 mô hình Yêu cầu 7 chiếm trọn 5 vị trí dẫn đầu. Leak-Free Ensemble đứng #1 với **RMSE \$2,365, MAE \$1,508, R2 = 0.900** (giảm **-\$292 RMSE / -11.0%** so với Baseline OLS \$2,658, và giảm **-\$434 RMSE / -15.5%** so với Baseline Ridge Champion \$2,799). Khoảng tin cậy cluster-bootstrap 95% của hiệu RMSE so với Baseline OLS là `[-$549, +$101]` và so với Ridge là `[-$905, +$69]` (điểm ước lượng âm mạnh nhưng cỡ mẫu holdout `n = 41` và hai điểm ngoại lệ đuôi cao khiến khoảng tin cậy cắt qua 0).
3. Trên **Leave-One-Brand-Out CV (khởi đầu lạnh cho hãng mới như Geely-Auto)**: khi một hãng hoàn toàn vắng mặt trong tập huấn luyện, sai số tăng gần gấp đôi vì mất 62.6% phương sai giải thích từ brand equity. Mô hình **RF-Raw + Physics (Brand-Free)** đạt kết quả tốt nhất trong các mô hình không dùng tier hardcode với **LOBO RMSE \$3,986** (vượt Baseline Brand-Free RF \$4,051), theo sau là bản phối trộn Cold-Start (`65% RF-BF + 35% LME-Pop`, RMSE \$4,011).

![So sánh CV RMSE các họ mô hình cùng ngưỡng sàn nhiễu bất khả kháng](figures/cv_comparison.png)

![Độ ổn định dấu của các biến dự báo qua 200 lần cluster-bootstrap](figures/req7_bootstrap_stability.png)

### 7.4 Khoảng dự báo Conformal không cần giả định chuẩn (OOF Log-Conformal 95% PI)

Vì Baseline Raw OLS vi phạm cả tính chuẩn lẫn đồng nhất phương sai, khoảng dự báo 95% cổ điển của nó vừa thiếu độ phủ vừa phình rộng vô ích ở phân khúc xe rẻ. Ta hiệu chỉnh phân vị thứ 95 của trị tuyệt đối phần dư log out-of-fold (`q95_log = 0.254`, tương ứng biên nhân `[-22.4%, +28.9%]`) hoàn toàn trên tập huấn luyện rồi áp dụng cho Ensemble:

| Phương pháp khoảng dự báo 95% | Độ phủ trên CV | Bề rộng trung vị CV | Độ phủ Holdout (n = 41) | Bề rộng trung vị Holdout |
|---|---:|---:|---:|---:|
| Baseline Raw OLS 95% PI (tham số) | 91.5% | \$7,556 | 90.2% (37/41) | \$7,080 |
| Req 7 Ensemble 95% Log-Conformal PI | 95.7% | \$5,504 (`-27.2%`) | 92.7% (38/41) | \$5,032 (`-28.9%`) |

Trên cả CV lẫn holdout, Log-Conformal PI vừa đạt độ phủ cao hơn vừa thu hẹp bề rộng trung vị gần 29% vì độ rộng tự động co giãn tỷ lệ theo tầm giá xe. Ba xe duy nhất nằm ngoài biên 95% trên holdout là `BMW #17` (giá \$41,315, cận trên \$40,983 chỉ thiếu \$332), `Mazda #67` (\$18,344, cận trên \$14,938) và `Subaru #139` (\$5,118, cận dưới \$5,380).

![So sánh khoảng dự báo 95% giữa Baseline Raw OLS và Req 7 Log-Conformal](figures/prediction_intervals.png)

### 7.5 Bộ mô phỏng định giá đối chứng cho Geely-Auto (Counterfactual pricing matrix)

Dùng Hierarchical LME đã khớp trên dữ liệu huấn luyện kết hợp kiểm tra chéo bằng RF Brand-Free, bảng dưới mô phỏng giá bán mục tiêu tại Mỹ cho 5 cấu hình xe Geely-Auto dưới 3 kịch bản định vị thương hiệu trích từ phân phối thực nghiệm của 22 hãng Mỹ/Âu/Nhật (`Value = -11.0%`, `Neutral = 0%`, `Mid-Premium = +15.9%`):

| Cấu hình đề xuất cho Geely-Auto | Trọng lượng / Rộng / Máy / HP | Giá định vị Value (-11.0%) | Giá định vị Neutral (0%) | Giá định vị Mid-Premium (+15.9%) | Biên Conformal 95% (Neutral) | Kiểm tra chéo RF Brand-Free |
|---|---|---:|---:|---:|---|---:|
| 1. Compact Value Sedan (Base) | 2,450 lb / 65.5" / 120 / 100 | \$10,215 | \$11,480 | \$13,305 | [\$8,904, \$14,801] | \$10,345 |
| 2. Compact Hatchback | 2,300 lb / 64.5" / 108 / 85 | \$8,547 | \$9,606 | \$11,133 | [\$7,451, \$12,385] | \$8,901 |
| 3. Midsize Turbo Sedan | 2,750 lb / 66.8" / 140 / 135 | \$13,856 | \$15,573 | \$18,048 | [\$12,079, \$20,078] | \$15,614 |
| 4. Near-Luxury RWD 6-Cyl Sedan | 3,150 lb / 68.5" / 180 / 165 | \$18,469 | \$20,757 | \$24,056 | [\$16,100, \$26,762] | \$17,587 |
| 5. Flagship Grand Tourer (Wide, V8) | 3,550 lb / 70.5" / 230 / 195 | \$24,093 | \$27,078 | \$31,382 | [\$21,003, \$34,911] | \$33,023 |

Ở cấu hình đề xuất trọng tâm (`3. Midsize Turbo Sedan`), cả Hierarchical LME vị thế trung tính (\$15,573) và mô hình phi tham số hoàn toàn không biết hãng RF Brand-Free (\$15,614) hội tụ trong vòng \$41, tạo độ tin cậy cao cho khung giá ra mắt từ \$13,900 đến \$15,600.

![Ma trận định giá mục tiêu theo cấu hình và vị thế thương hiệu cho Geely-Auto](figures/req7_geely_scenarios.png)

## 8. Giới hạn và hướng phát triển tiếp theo

1. Dữ liệu 205 quan sát mang tính thời điểm lịch sử (cơ cấu động cơ thập niên 1980, chưa có xe điện/hybrid, tính năng an toàn ADAS hay hệ thống giải trí). Trước khi chốt giá thương mại thực tế, Geely-Auto cần nạp lại cùng khung pipeline đa tầng này với dữ liệu thị trường Mỹ hiện hành.
2. Cỡ mẫu validation `n = 41` đủ để xác nhận xu hướng cải thiện nhất quán trên cả CV lẫn holdout, nhưng khoảng tin cậy bootstrap cho chênh lệch RMSE từng cặp vẫn rộng do 2 quan sát đuôi cao (`BMW #17` và `Mazda #67`).
3. Toàn bộ quy trình tái lập được kiểm định tự động qua 14 phép kiểm tra bất biến trong [tests/test_pipeline.R](tests/test_pipeline.R). Chạy lại toàn bộ pipeline bằng lệnh:

```bash
.venv/bin/python 00_preprocess.py && Rscript 01_model_selection.R && Rscript 02_evaluate_baseline.R && Rscript 03_advanced_improvements.R && Rscript tests/test_pipeline.R
```
