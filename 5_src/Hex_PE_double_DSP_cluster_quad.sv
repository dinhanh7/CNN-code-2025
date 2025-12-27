`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 06/17/2025 06:32:40 PM
// Design Name: 
// Module Name: Hex_PE_double_DSP_cluster_quad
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


module Hex_PE_double_DSP_cluster_quad(
    input  wire        clk,
    input  wire        reset_n,
    // 3 cặp IFM và Weightt
    input  wire [127:0]  Weight_0_d,
    input  wire [127:0]  Weight_1_d,
    input  wire [127:0]  Weight_2_d,
    input  wire [127:0]  Weight_3_d,
    input  wire [127:0]  IFM_d,
    // Tín hiệu điều khiển
    input  wire  [3:0] PE_reset,      
    input  wire  [3:0] PE_finish, 
    // Output
    output logic  [15:0]  OFM_0,
    output logic  [15:0]  OFM_1,
    output logic  [15:0]  OFM_2,
    output logic  [15:0]  OFM_3,
    output wire  [15:0]      valid
);
    logic [15:0]  OFM_0_q;
    logic [15:0]  OFM_1_q;
    logic [15:0]  OFM_2_q;
    logic [15:0]  OFM_3_q;
    logic [127:0]  Weight_0;
    logic [127:0]  Weight_1;
    logic [127:0]  Weight_2;
    logic [127:0]  Weight_3;
    logic [127:0]  IFM;
    always_ff @( posedge clk or negedge reset_n ) begin
        if(~reset_n) begin
            Weight_0 <= 0;
            Weight_1 <= 0;
            Weight_2 <= 0;
            Weight_3 <= 0;
            IFM <= 0;
        end
        else begin
            Weight_0 <= Weight_0_d;
            Weight_1 <= Weight_1_d;
            Weight_2 <= Weight_2_d;
            Weight_3 <= Weight_3_d;
            IFM <= IFM_d;
        end
        
    end
    Hex_PE_double_DSP instant_0 (
        .clk(clk),
        .reset_n(reset_n),
        .IFM1 (IFM[7:0]),
        .IFM2 (IFM[15:8]),
        .IFM3 (IFM[23:16]),
        .IFM4 (IFM[31:24]),
        .IFM5 (IFM[39:32]),
        .IFM6 (IFM[47:40]),
        .IFM7 (IFM[55:48]),
        .IFM8 (IFM[63:56]),
        .IFM9 (IFM[71:64]),
        .IFM10(IFM[79:72]),
        .IFM11(IFM[87:80]),
        .IFM12(IFM[95:88]),
        .IFM13(IFM[103:96]),
        .IFM14(IFM[111:104]),
        .IFM15(IFM[119:112]),
        .IFM16(IFM[127:120]),
        .Weight1_1 (Weight_0[7:0]),
        .Weight2_1 (Weight_0[15:8]),
        .Weight3_1 (Weight_0[23:16]),
        .Weight4_1 (Weight_0[31:24]),
        .Weight5_1 (Weight_0[39:32]),
        .Weight6_1 (Weight_0[47:40]),
        .Weight7_1 (Weight_0[55:48]),
        .Weight8_1 (Weight_0[63:56]),
        .Weight9_1 (Weight_0[71:64]),
        .Weight10_1(Weight_0[79:72]),
        .Weight11_1(Weight_0[87:80]),
        .Weight12_1 (Weight_0[95:88]),
        .Weight13_1 (Weight_0[103:96]),
        .Weight14_1 (Weight_0[111:104]),
        .Weight15_1 (Weight_0[119:112]),
        .Weight16_1 (Weight_0[127:120]),
        .Weight1_2 (Weight_1[7:0]),
        .Weight2_2 (Weight_1[15:8]),
        .Weight3_2 (Weight_1[23:16]),
        .Weight4_2 (Weight_1[31:24]),
        .Weight5_2 (Weight_1[39:32]),
        .Weight6_2 (Weight_1[47:40]),
        .Weight7_2 (Weight_1[55:48]),
        .Weight8_2 (Weight_1[63:56]),
        .Weight9_2 (Weight_1[71:64]),
        .Weight10_2 (Weight_1[79:72]),
        .Weight11_2 (Weight_1[87:80]),
        .Weight12_2 (Weight_1[95:88]),
        .Weight13_2 (Weight_1[103:96]),
        .Weight14_2 (Weight_1[111:104]),
        .Weight15_2 (Weight_1[119:112]),
        .Weight16_2 (Weight_1[127:120]),
        .PE_reset_1(PE_reset[0]),
        .PE_reset_2(PE_reset[1]),
        .PE_finish_1(PE_finish[0]),
        .PE_finish_2(PE_finish[1]),
        .valid_1(valid[0]),
        .valid_2(valid[1]),
        .OFM_1(OFM_0),
        .OFM_2(OFM_1)
    );

    Hex_PE_double_DSP instant_1 (
        .clk(clk),
        .reset_n(reset_n),
        .IFM1 (IFM[7:0]),
        .IFM2 (IFM[15:8]),
        .IFM3 (IFM[23:16]),
        .IFM4 (IFM[31:24]),
        .IFM5 (IFM[39:32]),
        .IFM6 (IFM[47:40]),
        .IFM7 (IFM[55:48]),
        .IFM8 (IFM[63:56]),
        .IFM9 (IFM[71:64]),
        .IFM10(IFM[79:72]),
        .IFM11(IFM[87:80]),
        .IFM12(IFM[95:88]),
        .IFM13(IFM[103:96]),
        .IFM14(IFM[111:104]),
        .IFM15(IFM[119:112]),
        .IFM16(IFM[127:120]),
        .Weight1_1 (Weight_2[7:0]),
        .Weight2_1 (Weight_2[15:8]),
        .Weight3_1 (Weight_2[23:16]),
        .Weight4_1 (Weight_2[31:24]),
        .Weight5_1 (Weight_2[39:32]),
        .Weight6_1 (Weight_2[47:40]),
        .Weight7_1 (Weight_2[55:48]),
        .Weight8_1 (Weight_2[63:56]),
        .Weight9_1 (Weight_2[71:64]),
        .Weight10_1(Weight_2[79:72]),
        .Weight11_1(Weight_2[87:80]),
        .Weight12_1 (Weight_2[95:88]),
        .Weight13_1 (Weight_2[103:96]),
        .Weight14_1 (Weight_2[111:104]),
        .Weight15_1 (Weight_2[119:112]),
        .Weight16_1 (Weight_2[127:120]),
        .Weight1_2 (Weight_3[7:0]),
        .Weight2_2 (Weight_3[15:8]),
        .Weight3_2 (Weight_3[23:16]),
        .Weight4_2 (Weight_3[31:24]),
        .Weight5_2 (Weight_3[39:32]),
        .Weight6_2 (Weight_3[47:40]),
        .Weight7_2 (Weight_3[55:48]),
        .Weight8_2 (Weight_3[63:56]),
        .Weight9_2 (Weight_3[71:64]),
        .Weight10_2 (Weight_3[79:72]),
        .Weight11_2 (Weight_3[87:80]),
        .Weight12_2 (Weight_3[95:88]),
        .Weight13_2 (Weight_3[103:96]),
        .Weight14_2 (Weight_3[111:104]),
        .Weight15_2 (Weight_3[119:112]),
        .Weight16_2 (Weight_3[127:120]),
        .PE_reset_1(PE_reset[2]),
        .PE_reset_2(PE_reset[3]),
        .PE_finish_1(PE_finish[2]),
        .PE_finish_2(PE_finish[3]),
        .valid_1(valid[2]),
        .valid_2(valid[3]),
        .OFM_1(OFM_2),
        .OFM_2(OFM_3)
    ); 
       
endmodule
