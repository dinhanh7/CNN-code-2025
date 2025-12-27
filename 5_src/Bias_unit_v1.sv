`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 06/05/2025 03:09:42 PM
// Design Name: 
// Module Name: Bias_unit
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module Bias_unit_v1(
    input clk,
    input reset_n,
    // Các tín hiệu đầu vào dữ liệu cho Layer 1 (16 kênh song song)
    input signed [15:0] data_in_1,
    input signed [15:0] data_in_2,
    input signed [15:0] data_in_3,
    input signed [15:0] data_in_4,
    input signed [15:0] data_in_5,
    input signed [15:0] data_in_6,
    input signed [15:0] data_in_7,
    input signed [15:0] data_in_8,
    input signed [15:0] data_in_9,
    input signed [15:0] data_in_10,
    input signed [15:0] data_in_11,
    input signed [15:0] data_in_12,
    input signed [15:0] data_in_13,
    input signed [15:0] data_in_14,
    input signed [15:0] data_in_15,
    input signed [15:0] data_in_16,
    // Các tín hiệu đầu vào dữ liệu cho Layer 2 (4 kênh song song)
    input signed [15:0] data_in_layer_2_1,
    input signed [15:0] data_in_layer_2_2,
    input signed [15:0] data_in_layer_2_3,
    input signed [15:0] data_in_layer_2_4,
    // Bias đầu vào: 128-bit chứa 16 giá trị bias 8-bit cho Layer 1
    input signed [127:0] bias_in,
    // Bias đầu vào: 32-bit chứa 4 giá trị bias 8-bit cho Layer 2
    input signed [31:0] bias_in_layer_2,
    //input reset_phase,
    input valid, // Tín hiệu cho phép tính toán bias Layer 1
    input valid_layer_2, // Tín hiệu cho phép tính toán bias Layer 2
    input [3:0] layer_index,
    input [15:0] OFM_C, // Số lượng kênh đầu ra (Output Feature Map Channels) cho Layer 1
    input [15:0] OFM_C_layer_2, // Số lượng kênh đầu ra cho Layer 2
    input done_block, // Tín hiệu báo kết thúc một khối xử lý
    
    // Địa chỉ đọc bias từ bộ nhớ
    output logic [31:0] addr_bias,
    output logic [31:0] addr_bias_layer_2,
    // Dữ liệu đầu ra sau khi cộng bias cho Layer 1
    output signed [15:0] data_out_1,
    output signed [15:0] data_out_2,
    output signed [15:0] data_out_3,
    output signed [15:0] data_out_4,
    output signed [15:0] data_out_5,
    output signed [15:0] data_out_6,
    output signed [15:0] data_out_7,
    output signed [15:0] data_out_8,
    output signed [15:0] data_out_9,
    output signed [15:0] data_out_10,
    output signed [15:0] data_out_11,
    output signed [15:0] data_out_12,
    output signed [15:0] data_out_13,
    output signed [15:0] data_out_14,
    output signed [15:0] data_out_15,
    output signed [15:0] data_out_16,
    // Dữ liệu đầu ra sau khi cộng bias và bão hòa (saturation) cho Layer 2
    output logic signed [15:0] data_out_layer_2_1,
    output logic signed [15:0] data_out_layer_2_2,
    output logic signed [15:0] data_out_layer_2_3,
    output logic signed [15:0] data_out_layer_2_4
    
    );
    // Các biến trung gian lưu kết quả cộng bias trước khi bão hòa cho Layer 2
    logic signed [15:0] data_out_layer_2_1_pre;
    logic signed [15:0] data_out_layer_2_2_pre;
    logic signed [15:0] data_out_layer_2_3_pre;
    logic signed [15:0] data_out_layer_2_4_pre;
    parameter  INCR_ADDR = 16; // Bước nhảy địa chỉ cho Layer 1 (do xử lý 16 kênh cùng lúc)

    // Khối logic tuần tự quản lý địa chỉ đọc bias
    always_ff @(posedge clk or negedge reset_n) begin
        if(~reset_n) begin
            addr_bias <= 0;
            addr_bias_layer_2 <= 64; // Địa chỉ khởi đầu mặc định cho Layer 2
            //data_out <= 0;
        end
        else begin
            if(done_block) begin
                // Khi hoàn thành block, reset địa chỉ về vị trí bắt đầu tương ứng
                // Layer 2 bắt đầu ngay sau vùng nhớ của Layer 1 (OFM_C)
                addr_bias_layer_2 <= OFM_C;
                addr_bias <= 0;
            end
            else begin
                // Logic tăng địa chỉ cho Layer 1
                if(valid) begin
                    // Nếu chưa duyệt hết các kênh OFM, tăng địa chỉ thêm 16
                    if(addr_bias < OFM_C  -16)
                    addr_bias <= addr_bias + INCR_ADDR;
                    else addr_bias <= 0; // Quay vòng về 0
                end
                // Logic tăng địa chỉ cho Layer 2
                if(valid_layer_2) begin
                    // Tăng địa chỉ thêm 4 (do xử lý 4 kênh cùng lúc)
                    if(addr_bias_layer_2 < OFM_C_layer_2 + OFM_C - 4 )
                    addr_bias_layer_2 <= addr_bias_layer_2 + 4 ;
                    else addr_bias_layer_2 <= OFM_C; // Quay vòng về vị trí bắt đầu của Layer 2
                end
            end
        end
    end

// Thực hiện cộng Bias cho Layer 1:
// Input 16-bit + Bias 8-bit (được mở rộng dấu $signed)
assign data_out_1  = data_in_1  + $signed(bias_in[7:0]);
assign data_out_2  = data_in_2  + $signed(bias_in[15:8]);
assign data_out_3  = data_in_3  + $signed(bias_in[23:16]);
assign data_out_4  = data_in_4  + $signed(bias_in[31:24]);
assign data_out_5  = data_in_5  + $signed(bias_in[39:32]);
assign data_out_6  = data_in_6  + $signed(bias_in[47:40]);
assign data_out_7  = data_in_7  + $signed(bias_in[55:48]);
assign data_out_8  = data_in_8  + $signed(bias_in[63:56]);
assign data_out_9  = data_in_9  + $signed(bias_in[71:64]);
assign data_out_10 = data_in_10 + $signed(bias_in[79:72]);
assign data_out_11 = data_in_11 + $signed(bias_in[87:80]);
assign data_out_12 = data_in_12 + $signed(bias_in[95:88]);
assign data_out_13 = data_in_13 + $signed(bias_in[103:96]);
assign data_out_14 = data_in_14 + $signed(bias_in[111:104]);
assign data_out_15 = data_in_15 + $signed(bias_in[119:112]);
assign data_out_16 = data_in_16 + $signed(bias_in[127:120]);

// Thực hiện cộng Bias cho Layer 2 (kết quả lưu vào biến tạm _pre):
assign data_out_layer_2_1_pre = data_in_layer_2_1 + $signed(bias_in_layer_2[7:0]);
assign data_out_layer_2_2_pre = data_in_layer_2_2 + $signed(bias_in_layer_2[15:8]);
assign data_out_layer_2_3_pre = data_in_layer_2_3 + $signed(bias_in_layer_2[23:16]);
assign data_out_layer_2_4_pre = data_in_layer_2_4 + $signed(bias_in_layer_2[31:24]);

// Khối logic tổ hợp xử lý Quantization (Lượng tử hóa) và Saturation (Bão hòa) cho Layer 2
always_comb begin
    // Kênh 1 Layer 2:
    // 1. Dịch phải 3 bit (>>> 3) tương đương chia cho 8 (Scaling)
    // 2. Kiểm tra tràn số (Saturation) để ép về phạm vi 8-bit có dấu [-128, 127]
    if((data_out_layer_2_1_pre >>> 3) > 127 ) data_out_layer_2_1 = 127; // Tràn trên
            else 
                if((data_out_layer_2_1_pre >>> 3) < -128) data_out_layer_2_1 = -128; // Tràn dưới
                else data_out_layer_2_1 = (data_out_layer_2_1_pre)>>> 3; // Giá trị hợp lệ

    // Kênh 2 Layer 2: Tương tự
    if((data_out_layer_2_2_pre >>> 3) > 127 ) data_out_layer_2_2 = 127;
            else 
                if((data_out_layer_2_2_pre >>> 3) < -128) data_out_layer_2_2 = -128;
                else data_out_layer_2_2 = (data_out_layer_2_2_pre)>>> 3;

    // Kênh 3 Layer 2: Tương tự
    if((data_out_layer_2_3_pre >>> 3) > 127 ) data_out_layer_2_3 = 127;
            else 
                if((data_out_layer_2_3_pre >>> 3) < -128) data_out_layer_2_3 = -128;
                else data_out_layer_2_3 = (data_out_layer_2_3_pre)>>> 3;

    // Kênh 4 Layer 2: Tương tự
    if((data_out_layer_2_4_pre >>> 3) > 127 ) data_out_layer_2_4 = 127;
            else 
                if((data_out_layer_2_4_pre >>> 3) < -128) data_out_layer_2_4 = -128;
                else data_out_layer_2_4 = (data_out_layer_2_4_pre)>>> 3;
end
endmodule
