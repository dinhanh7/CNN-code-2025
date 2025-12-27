/*
 * Module: Hex_PE_double_DSP
 * Mô tả: Module Processing Element (PE) kép thực hiện phép nhân-cộng dồn (MAC) 
 *        cho mạng CNN với 16 đầu vào IFM và 32 trọng số (16 cho mỗi PE)
 * Chức năng: Tính toán đồng thời 2 output feature map từ 1 input feature map
 */
module Hex_PE_double_DSP(
    input  wire        clk,          // Tín hiệu clock chính
    input  wire        reset_n,      // Tín hiệu reset âm (active low)
    
    // 16 đầu vào IFM (Input Feature Map) - chia sẻ cho cả 2 PE
    input  wire signed [7:0]  IFM1 , IFM2 , IFM3 , IFM4 , IFM5 , IFM6 , IFM7 , IFM8 , 
    input  wire signed [7:0]  IFM9 , IFM10 , IFM11 , IFM12 , IFM13 , IFM14 , IFM15 , IFM16 ,
    
    // Trọng số cho PE_1 (16 weights)
    input  wire signed [7:0]  Weight1_1 , Weight2_1 , Weight3_1 , Weight4_1 , Weight5_1 , Weight6_1 , Weight7_1 , Weight8_1,
    input  wire signed [7:0]  Weight9_1 , Weight10_1 , Weight11_1 , Weight12_1 , Weight13_1 , Weight14_1 , Weight15_1 , Weight16_1,
    
    // Trọng số cho PE_2 (16 weights)
    input  wire signed [7:0]  Weight1_2 , Weight2_2 , Weight3_2 , Weight4_2 , Weight5_2 , Weight6_2 , Weight7_2 , Weight8_2,
    input  wire signed [7:0]  Weight9_2 , Weight10_2 , Weight11_2 , Weight12_2 , Weight13_2 , Weight14_2 , Weight15_2 , Weight16_2,
    
    // Tín hiệu điều khiển cho từng PE
    input  wire         PE_reset_1,     // Reset tổng tích lũy cho PE_1
    input  wire        PE_finish_1,     // Báo hiệu PE_1 hoàn thành tính toán
    input  wire        PE_reset_2,     // Reset tổng tích lũy cho PE_2  
    input  wire        PE_finish_2,    // Báo hiệu PE_2 hoàn thành tính toán
    
    // Đầu ra
    output logic signed [15:0]  OFM_1,  // Output Feature Map của PE_1
    output logic signed [15:0]  OFM_2,  // Output Feature Map của PE_2
    output wire        valid_1,         // Tín hiệu valid cho OFM_1
    output wire        valid_2          // Tín hiệu valid cho OFM_2
);

    // === KHAI BÁO TÍN HIỆU TRUNG GIAN ===
    
    // Kết quả nhân cho PE_1 (16 phép nhân 8-bit cho kết quả 16-bit)
    wire signed [15:0] mul1_1, mul2_1, mul3_1, mul4_1, mul5_1, mul6_1, mul7_1, mul8_1;
    wire signed [15:0] mul9_1, mul10_1, mul11_1, mul12_1, mul13_1, mul14_1, mul15_1, mul16_1;

    // Kết quả nhân cho PE_2 (16 phép nhân 8-bit cho kết quả 16-bit)
    wire signed [15:0] mul1_2, mul2_2, mul3_2, mul4_2, mul5_2, mul6_2, mul7_2, mul8_2;
    wire signed [15:0] mul9_2, mul10_2, mul11_2, mul12_2, mul13_2, mul14_2, mul15_2, mul16_2;

    // Phiên bản unsigned của kết quả nhân (để xử lý dấu riêng biệt)
    logic [15:0] mul1_1_u, mul2_1_u, mul3_1_u, mul4_1_u, mul5_1_u, mul6_1_u, mul7_1_u, mul8_1_u;
    logic [15:0] mul9_1_u, mul10_1_u, mul11_1_u, mul12_1_u, mul13_1_u, mul14_1_u, mul15_1_u, mul16_1_u;
    logic [15:0] mul1_2_u, mul2_2_u, mul3_2_u, mul4_2_u, mul5_2_u, mul6_2_u, mul7_2_u, mul8_2_u;
    logic [15:0] mul9_2_u, mul10_2_u, mul11_2_u, mul12_2_u, mul13_2_u, mul14_2_u, mul15_2_u, mul16_2_u;

    // Thanh ghi lưu kết quả cộng trong cây cộng (Addition Tree) cho PE_1 và PE_2
    reg signed [15:0] add1_1, add2_1, add3_1, add4_1, add5_1, add6_1, add7_1, add8_1;
    reg signed [15:0] add1_2, add2_2, add3_2, add4_2, add5_2, add6_2, add7_2, add8_2;
    reg signed [15:0] add9_1, add10_1, add11_1, add12_1, add13_1, add14_1, add15_1;
    reg signed [15:0] add9_2, add10_2, add11_2, add12_2, add13_2, add14_2, add15_2;

    // Phiên bản unsigned của IFM (để xử lý dấu riêng biệt)
    logic [15:0] IFM_1_u, IFM_2_u, IFM_3_u, IFM_4_u, IFM_5_u, IFM_6_u, IFM_7_u, IFM_8_u;
    logic [15:0] IFM_9_u, IFM_10_u, IFM_11_u, IFM_12_u, IFM_13_u, IFM_14_u, IFM_15_u, IFM_16_u;

    // Phiên bản unsigned của Weight cho PE_1
    logic [15:0] Weight1_1_u, Weight2_1_u, Weight3_1_u, Weight4_1_u, Weight5_1_u, Weight6_1_u, Weight7_1_u, Weight8_1_u;
    logic [15:0] Weight9_1_u, Weight10_1_u, Weight11_1_u, Weight12_1_u, Weight13_1_u, Weight14_1_u, Weight15_1_u, Weight16_1_u;

    // Phiên bản unsigned của Weight cho PE_2
    logic [15:0] Weight1_2_u, Weight2_2_u, Weight3_2_u, Weight4_2_u, Weight5_2_u, Weight6_2_u, Weight7_2_u, Weight8_2_u;
    logic [15:0] Weight9_2_u, Weight10_2_u, Weight11_2_u, Weight12_2_u, Weight13_2_u, Weight14_2_u, Weight15_2_u, Weight16_2_u;
    
    // Bit dấu của kết quả nhân (XOR của bit dấu đầu vào)
    logic s_mul_1_1,  s_mul_2_1,  s_mul_3_1,  s_mul_4_1,  s_mul_5_1,  s_mul_6_1,  s_mul_7_1,  s_mul_8_1;
    logic s_mul_9_1,  s_mul_10_1, s_mul_11_1, s_mul_12_1, s_mul_13_1, s_mul_14_1, s_mul_15_1, s_mul_16_1;
    logic s_mul_1_2,  s_mul_2_2,  s_mul_3_2,  s_mul_4_2,  s_mul_5_2,  s_mul_6_2,  s_mul_7_2,  s_mul_8_2;
    logic s_mul_9_2,  s_mul_10_2, s_mul_11_2, s_mul_12_2, s_mul_13_2, s_mul_14_2, s_mul_15_2, s_mul_16_2;

    /*
     * BLOCK 1: XỬ LÝ DẤU VÀ LƯU KẾT QUẢ NHÂN
     * - Tính bit dấu của phép nhân bằng XOR bit dấu của IFM và Weight
     * - Lưu kết quả nhân unsigned vào thanh ghi
     */
    always_ff @( posedge clk or negedge reset_n ) begin 
        if(~reset_n) begin
            // Reset tất cả bit dấu về 0
         s_mul_1_1  <= 0;
         s_mul_2_1  <= 0;
         s_mul_3_1  <= 0;
         s_mul_4_1  <= 0;
         s_mul_5_1  <= 0;
         s_mul_6_1  <= 0;
         s_mul_7_1  <= 0;
         s_mul_8_1  <= 0;
         s_mul_9_1  <= 0;
         s_mul_10_1 <= 0;
         s_mul_11_1 <= 0;
         s_mul_12_1 <= 0;
         s_mul_13_1 <= 0;
         s_mul_14_1 <= 0;
         s_mul_15_1 <= 0;
         s_mul_16_1 <= 0;

         s_mul_1_2  <= 0;
         s_mul_2_2  <= 0;
         s_mul_3_2  <= 0;
         s_mul_4_2  <= 0;
         s_mul_5_2  <= 0;
         s_mul_6_2  <= 0;
         s_mul_7_2  <= 0;
         s_mul_8_2  <= 0;
         s_mul_9_2  <= 0;
         s_mul_10_2 <= 0;
         s_mul_11_2 <= 0;
         s_mul_12_2 <= 0;
         s_mul_13_2 <= 0;
         s_mul_14_2 <= 0;
         s_mul_15_2 <= 0;
         s_mul_16_2 <= 0;

        // Reset tất cả kết quả nhân unsigned về 0
        mul1_1_u   <= 0;
        mul2_1_u   <= 0;
        mul3_1_u   <= 0;
        mul4_1_u   <= 0;
        mul5_1_u   <= 0;
        mul6_1_u   <= 0;
        mul7_1_u   <= 0;
        mul8_1_u   <= 0;
        mul9_1_u   <= 0;
        mul10_1_u  <= 0;
        mul11_1_u  <= 0;
        mul12_1_u  <= 0;
        mul13_1_u  <= 0;
        mul14_1_u  <= 0;
        mul15_1_u  <= 0;
        mul16_1_u  <= 0;

        mul1_2_u   <= 0;
        mul2_2_u   <= 0;
        mul3_2_u   <= 0;
        mul4_2_u   <= 0;
        mul5_2_u   <= 0;
        mul6_2_u   <= 0;
        mul7_2_u   <= 0;
        mul8_2_u   <= 0;
        mul9_2_u   <= 0;
        mul10_2_u  <= 0;
        mul11_2_u  <= 0;
        mul12_2_u  <= 0;
        mul13_2_u  <= 0;
        mul14_2_u  <= 0;
        mul15_2_u  <= 0;
        mul16_2_u  <= 0;


        end
        else begin
         // Tính bit dấu cho PE_1 (XOR bit MSB của IFM và Weight)
         s_mul_1_1  <= IFM1[7]  ^ Weight1_1[7];
         s_mul_2_1  <= IFM2[7]  ^ Weight2_1[7];
         s_mul_3_1  <= IFM3[7]  ^ Weight3_1[7];
         s_mul_4_1  <= IFM4[7]  ^ Weight4_1[7];
         s_mul_5_1  <= IFM5[7]  ^ Weight5_1[7];
         s_mul_6_1  <= IFM6[7]  ^ Weight6_1[7];
         s_mul_7_1  <= IFM7[7]  ^ Weight7_1[7];
         s_mul_8_1  <= IFM8[7]  ^ Weight8_1[7];
         s_mul_9_1  <= IFM9[7]  ^ Weight9_1[7];
         s_mul_10_1 <= IFM10[7] ^ Weight10_1[7];
         s_mul_11_1 <= IFM11[7] ^ Weight11_1[7];
         s_mul_12_1 <= IFM12[7] ^ Weight12_1[7];
         s_mul_13_1 <= IFM13[7] ^ Weight13_1[7];
         s_mul_14_1 <= IFM14[7] ^ Weight14_1[7];
         s_mul_15_1 <= IFM15[7] ^ Weight15_1[7];
         s_mul_16_1 <= IFM16[7] ^ Weight16_1[7];


         // Tính bit dấu cho PE_2
         s_mul_1_2  <= IFM1[7]  ^ Weight1_2[7];
         s_mul_2_2  <= IFM2[7]  ^ Weight2_2[7];
         s_mul_3_2  <= IFM3[7]  ^ Weight3_2[7];
         s_mul_4_2  <= IFM4[7]  ^ Weight4_2[7];
         s_mul_5_2  <= IFM5[7]  ^ Weight5_2[7];
         s_mul_6_2  <= IFM6[7]  ^ Weight6_2[7];
         s_mul_7_2  <= IFM7[7]  ^ Weight7_2[7];
         s_mul_8_2  <= IFM8[7]  ^ Weight8_2[7];
         s_mul_9_2  <= IFM9[7]  ^ Weight9_2[7];
         s_mul_10_2 <= IFM10[7] ^ Weight10_2[7];
         s_mul_11_2 <= IFM11[7] ^ Weight11_2[7];
         s_mul_12_2 <= IFM12[7] ^ Weight12_2[7];
         s_mul_13_2 <= IFM13[7] ^ Weight13_2[7];
         s_mul_14_2 <= IFM14[7] ^ Weight14_2[7];
         s_mul_15_2 <= IFM15[7] ^ Weight15_2[7];
         s_mul_16_2 <= IFM16[7] ^ Weight16_2[7];
            
            // Lưu kết quả nhân unsigned từ DSP block (16 bit thấp cho PE_1)
       mul1_1_u <= mul1_c[15:0];
       mul2_1_u <= mul2_c[15:0];
       mul3_1_u <= mul3_c[15:0];
       mul4_1_u <= mul4_c[15:0];
       mul5_1_u <= mul5_c[15:0];
       mul6_1_u <= mul6_c[15:0];
       mul7_1_u <= mul7_c[15:0];
       mul8_1_u <= mul8_c[15:0];
       mul9_1_u <= mul9_c[15:0];
       mul10_1_u <= mul10_c[15:0];
       mul11_1_u <= mul11_c[15:0];
       mul12_1_u <= mul12_c[15:0];
       mul13_1_u <= mul13_c[15:0];
       mul14_1_u <= mul14_c[15:0];
       mul15_1_u <= mul15_c[15:0];
       mul16_1_u <= mul16_c[15:0];

       // Lưu kết quả nhân unsigned từ DSP block (16 bit cao cho PE_2)  
       mul1_2_u <= mul1_c[33:18];
    mul2_2_u <= mul2_c[33:18];
   mul3_2_u <= mul3_c[33:18];
   mul4_2_u <= mul4_c[33:18];
   mul5_2_u <= mul5_c[33:18];
   mul6_2_u <= mul6_c[33:18];
   mul7_2_u <= mul7_c[33:18];
   mul8_2_u <= mul8_c[33:18];
   mul9_2_u <= mul9_c[33:18];
   mul10_2_u <= mul10_c[33:18];
   mul11_2_u <= mul11_c[33:18];
   mul12_2_u <= mul12_c[33:18];
   mul13_2_u <= mul13_c[33:18];
   mul14_2_u <= mul14_c[33:18];
   mul15_2_u <= mul15_c[33:18];
   mul16_2_u <= mul16_c[33:18];

        end
        

    end
    /*
     * BLOCK 2: CHUYỂN ĐỔI SỐ CÓ DẤU THÀNH SỐ KHÔNG DẤU (TWO'S COMPLEMENT)
     * - Nếu số âm (bit MSB = 1), chuyển thành dương bằng phép bù 2
     * - Nếu số dương (bit MSB = 0), giữ nguyên
     */
    // Chuyển đổi IFM từ signed sang unsigned
    assign IFM_1_u   = (IFM1[7])  ? (~IFM1  + 1) : IFM1;   assign IFM_2_u   = (IFM2[7])  ? (~IFM2  + 1) : IFM2;
    assign IFM_3_u   = (IFM3[7])  ? (~IFM3  + 1) : IFM3;   assign IFM_4_u   = (IFM4[7])  ? (~IFM4  + 1) : IFM4;
    assign IFM_5_u   = (IFM5[7])  ? (~IFM5  + 1) : IFM5;   assign IFM_6_u   = (IFM6[7])  ? (~IFM6  + 1) : IFM6;
    assign IFM_7_u   = (IFM7[7])  ? (~IFM7  + 1) : IFM7;   assign IFM_8_u   = (IFM8[7])  ? (~IFM8  + 1) : IFM8;
    assign IFM_9_u   = (IFM9[7])  ? (~IFM9  + 1) : IFM9;   assign IFM_10_u  = (IFM10[7]) ? (~IFM10 + 1) : IFM10;
    assign IFM_11_u  = (IFM11[7]) ? (~IFM11 + 1) : IFM11;  assign IFM_12_u  = (IFM12[7]) ? (~IFM12 + 1) : IFM12;
    assign IFM_13_u  = (IFM13[7]) ? (~IFM13 + 1) : IFM13;  assign IFM_14_u  = (IFM14[7]) ? (~IFM14 + 1) : IFM14;
    assign IFM_15_u  = (IFM15[7]) ? (~IFM15 + 1) : IFM15;  assign IFM_16_u  = (IFM16[7]) ? (~IFM16 + 1) : IFM16;

    // Chuyển đổi Weight PE_1 từ signed sang unsigned  
    assign Weight1_1_u   = (Weight1_1[7])  ? (~Weight1_1  + 1) : Weight1_1;   assign Weight2_1_u   = (Weight2_1[7])  ? (~Weight2_1  + 1) : Weight2_1;
    assign Weight3_1_u   = (Weight3_1[7])  ? (~Weight3_1  + 1) : Weight3_1;   assign Weight4_1_u   = (Weight4_1[7])  ? (~Weight4_1  + 1) : Weight4_1;
    assign Weight5_1_u   = (Weight5_1[7])  ? (~Weight5_1  + 1) : Weight5_1;   assign Weight6_1_u   = (Weight6_1[7])  ? (~Weight6_1  + 1) : Weight6_1;
    assign Weight7_1_u   = (Weight7_1[7])  ? (~Weight7_1  + 1) : Weight7_1;   assign Weight8_1_u   = (Weight8_1[7])  ? (~Weight8_1  + 1) : Weight8_1;
    assign Weight9_1_u   = (Weight9_1[7])  ? (~Weight9_1  + 1) : Weight9_1;   assign Weight10_1_u  = (Weight10_1[7]) ? (~Weight10_1 + 1) : Weight10_1;
    assign Weight11_1_u  = (Weight11_1[7]) ? (~Weight11_1 + 1) : Weight11_1;  assign Weight12_1_u  = (Weight12_1[7]) ? (~Weight12_1 + 1) : Weight12_1;
    assign Weight13_1_u  = (Weight13_1[7]) ? (~Weight13_1 + 1) : Weight13_1;  assign Weight14_1_u  = (Weight14_1[7]) ? (~Weight14_1 + 1) : Weight14_1;
    assign Weight15_1_u  = (Weight15_1[7]) ? (~Weight15_1 + 1) : Weight15_1;  assign Weight16_1_u  = (Weight16_1[7]) ? (~Weight16_1 + 1) : Weight16_1;

    // Chuyển đổi Weight PE_2 từ signed sang unsigned
    assign Weight1_2_u   = (Weight1_2[7])  ? (~Weight1_2  + 1) : Weight1_2;   assign Weight2_2_u   = (Weight2_2[7])  ? (~Weight2_2  + 1) : Weight2_2;
    assign Weight3_2_u   = (Weight3_2[7])  ? (~Weight3_2  + 1) : Weight3_2;   assign Weight4_2_u   = (Weight4_2[7])  ? (~Weight4_2  + 1) : Weight4_2;
    assign Weight5_2_u   = (Weight5_2[7])  ? (~Weight5_2  + 1) : Weight5_2;   assign Weight6_2_u   = (Weight6_2[7])  ? (~Weight6_2  + 1) : Weight6_2;
    assign Weight7_2_u   = (Weight7_2[7])  ? (~Weight7_2  + 1) : Weight7_2;   assign Weight8_2_u   = (Weight8_2[7])  ? (~Weight8_2  + 1) : Weight8_2;
    assign Weight9_2_u   = (Weight9_2[7])  ? (~Weight9_2  + 1) : Weight9_2;   assign Weight10_2_u  = (Weight10_2[7]) ? (~Weight10_2 + 1) : Weight10_2;
    assign Weight11_2_u  = (Weight11_2[7]) ? (~Weight11_2 + 1) : Weight11_2;  assign Weight12_2_u  = (Weight12_2[7]) ? (~Weight12_2 + 1) : Weight12_2;
    assign Weight13_2_u  = (Weight13_2[7]) ? (~Weight13_2 + 1) : Weight13_2;  assign Weight14_2_u  = (Weight14_2[7]) ? (~Weight14_2 + 1) : Weight14_2;
    assign Weight15_2_u  = (Weight15_2[7]) ? (~Weight15_2 + 1) : Weight15_2;  assign Weight16_2_u  = (Weight16_2[7]) ? (~Weight16_2 + 1) : Weight16_2;

    // Tín hiệu điều khiển và tích lũy
    wire [19:0] sum_d_1, sum_d_2;  // Giá trị tổng mới của mỗi PE
    reg  [19:0] sum_q_1, sum_q_2;   // Thanh ghi lưu giá trị tổng tích lũy
    reg  [19:0] mul_sum_1 ,mul_sum_2; // Giá trị tổng trước đó (có thể reset)
    reg        valid_r_1, valid_r_2;  // Thanh ghi cờ valid cho mỗi PE
    
    /*
     * BLOCK 3: THIẾT LẬP DSP BLOCK ĐỂ THỰC HIỆN PHÉP NHÂN SONG SONG
     * - Kết hợp 2 weight thành 1 số 27-bit để sử dụng 1 DSP cho 2 phép nhân
     * - IFM giữ nguyên 18-bit
     * - Kết quả 45-bit chứa 2 kết quả nhân 16-bit
     */
    logic [17:0]  IFM1_c , IFM2_c , IFM3_c , IFM4_c , IFM5_c , IFM6_c , IFM7_c , IFM8_c;
    logic [17:0]  IFM9_c , IFM10_c , IFM11_c , IFM12_c , IFM13_c , IFM14_c , IFM15_c , IFM16_c;
    logic [26:0]  Weight1_c, Weight2_c, Weight3_c, Weight4_c, Weight5_c, Weight6_c, Weight7_c, Weight8_c;
    logic [26:0]  Weight9_c, Weight10_c, Weight11_c, Weight12_c, Weight13_c, Weight14_c, Weight15_c, Weight16_c;
    logic [44:0]  mul1_c, mul2_c, mul3_c, mul4_c, mul5_c, mul6_c, mul7_c, mul8_c;
    logic [44:0]  mul9_c, mul10_c, mul11_c, mul12_c, mul13_c, mul14_c, mul15_c, mul16_c;
    
    // Kết hợp 2 weight thành 1 số: Weight_PE2 << 18 | Weight_PE1
    assign Weight1_c = Weight1_1_u + (Weight1_2_u << 18);   assign Weight2_c = Weight2_1_u + (Weight2_2_u << 18);
    assign Weight3_c = Weight3_1_u + (Weight3_2_u << 18);   assign Weight4_c = Weight4_1_u + (Weight4_2_u << 18);
    assign Weight5_c = Weight5_1_u + (Weight5_2_u << 18);   assign Weight6_c = Weight6_1_u + (Weight6_2_u << 18);
    assign Weight7_c = Weight7_1_u + (Weight7_2_u << 18);   assign Weight8_c = Weight8_1_u + (Weight8_2_u << 18);
    assign Weight9_c = Weight9_1_u + (Weight9_2_u << 18);   assign Weight10_c = Weight10_1_u + (Weight10_2_u << 18);
    assign Weight11_c = Weight11_1_u + (Weight11_2_u << 18); assign Weight12_c = Weight12_1_u + (Weight12_2_u << 18);
    assign Weight13_c = Weight13_1_u + (Weight13_2_u << 18); assign Weight14_c = Weight14_1_u + (Weight14_2_u << 18);
    assign Weight15_c = Weight15_1_u + (Weight15_2_u << 18); assign Weight16_c = Weight16_1_u + (Weight16_2_u << 18);
    
    // Gán IFM cho DSP (mở rộng từ 8-bit lên 18-bit)
    assign IFM1_c  = IFM_1_u;   assign IFM2_c  = IFM_2_u;   assign IFM3_c  = IFM_3_u;   assign IFM4_c  = IFM_4_u;
    assign IFM5_c  = IFM_5_u;   assign IFM6_c  = IFM_6_u;   assign IFM7_c  = IFM_7_u;   assign IFM8_c  = IFM_8_u;
    assign IFM9_c  = IFM_9_u;   assign IFM10_c = IFM_10_u;  assign IFM11_c = IFM_11_u;  assign IFM12_c = IFM_12_u;
    assign IFM13_c = IFM_13_u;  assign IFM14_c = IFM_14_u;  assign IFM15_c = IFM_15_u;  assign IFM16_c = IFM_16_u;

    // Thực hiện 16 phép nhân song song bằng DSP block
    assign mul1_c = IFM1_c * Weight1_c;     assign mul2_c = IFM2_c * Weight2_c;     assign mul3_c = IFM3_c * Weight3_c;     assign mul4_c = IFM4_c * Weight4_c;
    assign mul5_c = IFM5_c * Weight5_c;     assign mul6_c = IFM6_c * Weight6_c;     assign mul7_c = IFM7_c * Weight7_c;     assign mul8_c = IFM8_c * Weight8_c;
    assign mul9_c = IFM9_c * Weight9_c;     assign mul10_c = IFM10_c * Weight10_c;  assign mul11_c = IFM11_c * Weight11_c;  assign mul12_c = IFM12_c * Weight12_c;
    assign mul13_c = IFM13_c * Weight13_c;  assign mul14_c = IFM14_c * Weight14_c;  assign mul15_c = IFM15_c * Weight15_c;  assign mul16_c = IFM16_c * Weight16_c;

    /*
     * BLOCK 4: CHUYỂN ĐỔI KẾT QUẢ NHÂN TRỞ LẠI DẠNG SIGNED
     * - Dựa vào bit dấu đã tính, chuyển kết quả unsigned thành signed
     * - Nếu bit dấu = 1 (âm), thực hiện phép bù 2
     */
    assign mul1_1  = s_mul_1_1  ? (~mul1_1_u  + 1) : mul1_1_u;   assign mul2_1  = s_mul_2_1  ? (~mul2_1_u  + 1) : mul2_1_u;
    assign mul3_1  = s_mul_3_1  ? (~mul3_1_u  + 1) : mul3_1_u;   assign mul4_1  = s_mul_4_1  ? (~mul4_1_u  + 1) : mul4_1_u;
    assign mul5_1  = s_mul_5_1  ? (~mul5_1_u  + 1) : mul5_1_u;   assign mul6_1  = s_mul_6_1  ? (~mul6_1_u  + 1) : mul6_1_u;
    assign mul7_1  = s_mul_7_1  ? (~mul7_1_u  + 1) : mul7_1_u;   assign mul8_1  = s_mul_8_1  ? (~mul8_1_u  + 1) : mul8_1_u;
    assign mul9_1  = s_mul_9_1  ? (~mul9_1_u  + 1) : mul9_1_u;   assign mul10_1 = s_mul_10_1 ? (~mul10_1_u + 1) : mul10_1_u;
    assign mul11_1 = s_mul_11_1 ? (~mul11_1_u + 1) : mul11_1_u;  assign mul12_1 = s_mul_12_1 ? (~mul12_1_u + 1) : mul12_1_u;
    assign mul13_1 = s_mul_13_1 ? (~mul13_1_u + 1) : mul13_1_u;  assign mul14_1 = s_mul_14_1 ? (~mul14_1_u + 1) : mul14_1_u;
    assign mul15_1 = s_mul_15_1 ? (~mul15_1_u + 1) : mul15_1_u;  assign mul16_1 = s_mul_16_1 ? (~mul16_1_u + 1) : mul16_1_u;

    assign mul1_2  = s_mul_1_2  ? (~mul1_2_u  + 1) : mul1_2_u;   assign mul2_2  = s_mul_2_2  ? (~mul2_2_u  + 1) : mul2_2_u;
    assign mul3_2  = s_mul_3_2  ? (~mul3_2_u  + 1) : mul3_2_u;   assign mul4_2  = s_mul_4_2  ? (~mul4_2_u  + 1) : mul4_2_u;
    assign mul5_2  = s_mul_5_2  ? (~mul5_2_u  + 1) : mul5_2_u;   assign mul6_2  = s_mul_6_2  ? (~mul6_2_u  + 1) : mul6_2_u;
    assign mul7_2  = s_mul_7_2  ? (~mul7_2_u  + 1) : mul7_2_u;   assign mul8_2  = s_mul_8_2  ? (~mul8_2_u  + 1) : mul8_2_u;
    assign mul9_2  = s_mul_9_2  ? (~mul9_2_u  + 1) : mul9_2_u;   assign mul10_2 = s_mul_10_2 ? (~mul10_2_u + 1) : mul10_2_u;
    assign mul11_2 = s_mul_11_2 ? (~mul11_2_u + 1) : mul11_2_u;  assign mul12_2 = s_mul_12_2 ? (~mul12_2_u + 1) : mul12_2_u;
    assign mul13_2 = s_mul_13_2 ? (~mul13_2_u + 1) : mul13_2_u;  assign mul14_2 = s_mul_14_2 ? (~mul14_2_u + 1) : mul14_2_u;
    assign mul15_2 = s_mul_15_2 ? (~mul15_2_u + 1) : mul15_2_u;  assign mul16_2 = s_mul_16_2 ? (~mul16_2_u + 1) : mul16_2_u;

    /*
     * BLOCK 5: CÂY CỘNG (ADDITION TREE) - PIPELINE 4 TẦNG
     * Tầng 1: Cộng từng cặp (16 -> 8)
     * Tầng 2: Cộng từng cặp (8 -> 4) 
     * Tầng 3: Cộng từng cặp (4 -> 2)
     * Tầng 4: Cộng cuối cùng (2 -> 1)
     */
    always_ff @(posedge clk or negedge reset_n) begin
        if (~reset_n) begin
            // Reset tất cả thanh ghi cộng về 0
            add1_1 <= 0; add2_1 <= 0; add3_1 <= 0; add4_1 <= 0; add5_1 <= 0; add6_1 <= 0; add7_1 <= 0; add8_1 <= 0;
            add9_1 <= 0; add10_1 <= 0; add11_1 <= 0; add12_1 <= 0; add13_1 <= 0; add14_1 <= 0; add15_1 <= 0;
            
            add1_2 <= 0; add2_2 <= 0; add3_2 <= 0; add4_2 <= 0; add5_2 <= 0; add6_2 <= 0; add7_2 <= 0; add8_2 <= 0;
            add9_2 <= 0; add10_2 <= 0; add11_2 <= 0; add12_2 <= 0; add13_2 <= 0; add14_2 <= 0; add15_2 <= 0;
        end
        else begin
            // Tầng 1: Cộng từng cặp (16 kết quả nhân -> 8 kết quả cộng)
            add1_1 <= mul1_1 + mul2_1;     add2_1 <= mul3_1 + mul4_1;     add3_1 <= mul5_1 + mul6_1;     add4_1 <= mul7_1 + mul8_1;
            add5_1 <= mul9_1 + mul10_1;    add6_1 <= mul11_1 + mul12_1;   add7_1 <= mul13_1 + mul14_1;   add8_1 <= mul15_1 + mul16_1;

            // Tầng 2: Cộng từng cặp (8 -> 4)
            add9_1 <= add1_1 + add2_1;     add10_1 <= add3_1 + add4_1;    add11_1 <= add5_1 + add6_1;    add12_1 <= add7_1 + add8_1;

            // Tầng 3: Cộng từng cặp (4 -> 2)
            add13_1 <= add9_1 + add10_1;   add14_1 <= add11_1 + add12_1;
            
            // Tầng 4: Cộng cuối cùng (2 -> 1) - Kết quả cuối cùng của PE_1
            add15_1 <= add13_1 + add14_1;

            // Thực hiện tương tự cho PE_2
            add1_2 <= mul1_2 + mul2_2;     add2_2 <= mul3_2 + mul4_2;     add3_2 <= mul5_2 + mul6_2;     add4_2 <= mul7_2 + mul8_2;
            add5_2 <= mul9_2 + mul10_2;    add6_2 <= mul11_2 + mul12_2;   add7_2 <= mul13_2 + mul14_2;   add8_2 <= mul15_2 + mul16_2;

            add9_2 <= add1_2 + add2_2;     add10_2 <= add3_2 + add4_2;    add11_2 <= add5_2 + add6_2;    add12_2 <= add7_2 + add8_2;

            add13_2 <= add9_2 + add10_2;   add14_2 <= add11_2 + add12_2;
            add15_2 <= add13_2 + add14_2;  // Kết quả cuối cùng của PE_2
        end
    end

    /*
     * BLOCK 6: TÍCH LŨY (ACCUMULATION)
     * - Cộng kết quả hiện tại với tổng tích lũy trước đó
     * - Có thể reset tổng tích lũy bằng tín hiệu PE_reset
     */
    assign sum_d_1 = add15_1 + mul_sum_1 ; // Tổng mới cho PE_1
    assign sum_d_2 = add15_2 + mul_sum_2 ; // Tổng mới cho PE_2

    // Thanh ghi lưu tổng tích lũy
    always @(posedge clk or negedge reset_n) begin
        if (~reset_n) begin
            sum_q_1 <= 0;
            sum_q_2 <= 0;
        end
        else begin
            sum_q_1 <= sum_d_1;  // Lưu tổng mới
            sum_q_2 <= sum_d_2; 
        end
    end

    // Logic reset có điều kiện cho tổng tích lũy
    assign mul_sum_1 = (PE_reset_1) ? 0 : sum_q_1 ;  // Reset nếu PE_reset_1 = 1
    assign mul_sum_2 = (PE_reset_2) ? 0 : sum_q_2 ;  // Reset nếu PE_reset_2 = 1

    /*
     * BLOCK 7: LOGIC ĐIỀU KHIỂN VALID
     * - Tạo tín hiệu valid khi PE hoàn thành tính toán
     * - Valid được set khi PE_finish = 1, reset sau 1 clock
     */
    always @(posedge clk or negedge reset_n) begin
        if (~reset_n) begin
            valid_r_1 <= 1'b0;
        end else if (PE_finish_1) begin
            valid_r_1 <= 1'b1;  // Set valid khi PE_1 hoàn thành
        end else begin
            valid_r_1 <= 1'b0;  // Clear valid ở clock tiếp theo
        end
    end

    always @(posedge clk or negedge reset_n) begin
        if (~reset_n) begin
            valid_r_2 <= 1'b0;
        end else if (PE_finish_2) begin
            valid_r_2 <= 1'b1;  // Set valid khi PE_2 hoàn thành
        end else begin
            valid_r_2 <= 1'b0;  // Clear valid ở clock tiếp theo
        end
    end

    /*
     * BLOCK 8: GÁN OUTPUT
     * - OFM_1, OFM_2: Kết quả Output Feature Map
     * - valid_1, valid_2: Tín hiệu báo kết quả hợp lệ
     * 
     * Lưu ý: Code có phần saturation logic bị comment, 
     * hiện tại output trực tiếp từ accumulator
     */
    assign OFM_1 = sum_q_1;    // Output cho PE_1
    assign OFM_2 = sum_q_2;    // Output cho PE_2
    assign valid_1 = valid_r_1; // Valid flag cho PE_1
    assign valid_2 = valid_r_2; // Valid flag cho PE_2

endmodule

/*
 * TÓM TẮT LUỒNG DỮ LIỆU:
 * 1. IFM và Weight được chuyển đổi từ signed sang unsigned
 * 2. DSP block thực hiện 16 phép nhân song song (2 PE cùng lúc)  
 * 3. Kết quả nhân được chuyển đổi trở lại signed
 * 4. Cây cộng 4 tầng tính tổng 16 kết quả nhân cho mỗi PE
 * 5. Kết quả được tích lũy với giá trị trước đó
 * 6. Output và valid signal được tạo ra dựa trên control signal
 */
            add7_1 <= mul13_1 + mul14_1;
            add8_1 <= mul15_1 + mul16_1;

            add9_1 <= add1_1 + add2_1;
            add10_1 <= add3_1 + add4_1;
            add11_1 <= add5_1 + add6_1;
            add12_1 <= add7_1 + add8_1;

            add13_1 <= add9_1 + add10_1;
            add14_1 <= add11_1 + add12_1;
            add15_1 <= add13_1 + add14_1;

            // Cộng dồn cho PE_2
            add1_2 <= mul1_2 + mul2_2;
            add2_2 <= mul3_2 + mul4_2;
            add3_2 <= mul5_2 + mul6_2;
            add4_2 <= mul7_2 + mul8_2;
            add5_2 <= mul9_2 + mul10_2;
            add6_2 <= mul11_2 + mul12_2;
            add7_2 <= mul13_2 + mul14_2;
            add8_2 <= mul15_2 + mul16_2;

            add9_2 <= add1_2 + add2_2;
            add10_2 <= add3_2 + add4_2;
            add11_2 <= add5_2 + add6_2;
            add12_2 <= add7_2 + add8_2;

            add13_2 <= add9_2 + add10_2;
            add14_2 <= add11_2 + add12_2;
            add15_2 <= add13_2 + add14_2;
        end
    end

    assign sum_d_1 = add15_1 + mul_sum_1 ; // Tổng cho PE_1
    assign sum_d_2 = add15_2 + mul_sum_2 ; // Tổng cho PE_2

    always @(posedge clk or negedge reset_n) begin
        if (~reset_n) begin
            sum_q_1 <= 0;
            sum_q_2 <= 0;
        end
        else begin
            sum_q_1 <= sum_d_1; 
            sum_q_2 <= sum_d_2; 
        end
    end

    assign mul_sum_1 = (PE_reset_1) ? 0 : sum_q_1 ;
    assign mul_sum_2 = (PE_reset_2) ? 0 : sum_q_2 ;

    // --- Cài đặt valid cho PE_1 và PE_2 ---
    always @(posedge clk or negedge reset_n) begin
        if (~reset_n) begin
            valid_r_1 <= 1'b0;
        end else if (PE_finish_1) begin
            valid_r_1 <= 1'b1;
        end else begin
            valid_r_1 <= 1'b0;
        end
    end

    always @(posedge clk or negedge reset_n) begin
        if (~reset_n) begin
            valid_r_2 <= 1'b0;
        end else if (PE_finish_2) begin
            valid_r_2 <= 1'b1;
        end else begin
            valid_r_2 <= 1'b0;
        end
    end
    // always_comb begin 
    //     if( (sum_q_1 >> 6) > 511 ) OFM_1 = 16'h7FFF;
    //     else if ((sum_q_1 >> 6) < -512 )  OFM_1 = 16'hFE00; 
    //         else OFM_1 = sum_q_1;
    // end
    // always_comb begin 
    //     if((sum_q_2 >> 6) > 511 ) OFM_2 =  16'h7FFF;
    //     else if ((sum_q_2>>6) < -512 )  OFM_2 = 16'hFE00; 
    //         else OFM_2 = sum_q_2;
    // end
    // Gán các ngõ ra cho PE_1 và PE_2
    assign OFM_1 = sum_q_1;
    assign OFM_2 = sum_q_2;
    assign valid_1 = valid_r_1;
    assign valid_2 = valid_r_2;

endmodule
