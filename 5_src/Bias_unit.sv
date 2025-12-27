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


module Bias_unit(
    input clk,
    input reset_n,
    input [15:0] data_in_1,
    input [15:0] data_in_2,
    input [15:0] data_in_3,
    input [15:0] data_in_4,
    input [15:0] data_in_5,
    input [15:0] data_in_6,
    input [15:0] data_in_7,
    input [15:0] data_in_8,
    input [15:0] data_in_9,
    input [15:0] data_in_10,
    input [15:0] data_in_11,
    input [15:0] data_in_12,
    input [15:0] data_in_13,
    input [15:0] data_in_14,
    input [15:0] data_in_15,
    input [15:0] data_in_16,
    input [127:0] bias_in,
    //input reset_phase,
    input valid,
    input [3:0] layer_index,
    input [15:0] OFM_C,
    
    output logic [31:0] addr_bias,
    output [15:0] data_out_1,
    output [15:0] data_out_2,
    output [15:0] data_out_3,
    output [15:0] data_out_4,
    output [15:0] data_out_5,
    output [15:0] data_out_6,
    output [15:0] data_out_7,
    output [15:0] data_out_8,
    output [15:0] data_out_9,
    output [15:0] data_out_10,
    output [15:0] data_out_11,
    output [15:0] data_out_12,
    output [15:0] data_out_13,
    output [15:0] data_out_14,
    output [15:0] data_out_15,
    output [15:0] data_out_16
    
    );
    parameter  INCR_ADDR = 16;
    logic [31:0] base_addr;
    always_comb begin
        case(layer_index) 

        0 : base_addr = 0;
        1 : base_addr = 64;
        2 : base_addr = 96; 
        3 : base_addr = 224;
        4 : base_addr = 256;
        5 : base_addr = 384;
        6 : base_addr = 432;
        7 : base_addr = 624;
        default : base_addr = 0;
    endcase

    end
    always_ff @(posedge clk or negedge reset_n) begin
        if(~reset_n) begin
            addr_bias <= 0;
            //data_out <= 0;
        end
        else begin
            if(valid) begin
                if(addr_bias < OFM_C + base_addr)
                addr_bias <= addr_bias + INCR_ADDR;
                else addr_bias <= base_addr;
            end
        end
    end

assign data_out_1  = data_in_1  + bias_in[7:0];
assign data_out_2  = data_in_2  + bias_in[15:8];
assign data_out_3  = data_in_3  + bias_in[23:16];
assign data_out_4  = data_in_4  + bias_in[31:24];
assign data_out_5  = data_in_5  + bias_in[39:32];
assign data_out_6  = data_in_6  + bias_in[47:40];
assign data_out_7  = data_in_7  + bias_in[55:48];
assign data_out_8  = data_in_8  + bias_in[63:56];
assign data_out_9  = data_in_9  + bias_in[71:64];
assign data_out_10 = data_in_10 + bias_in[79:72];
assign data_out_11 = data_in_11 + bias_in[87:80];
assign data_out_12 = data_in_12 + bias_in[95:88];
assign data_out_13 = data_in_13 + bias_in[103:96];
assign data_out_14 = data_in_14 + bias_in[111:104];
assign data_out_15 = data_in_15 + bias_in[119:112];
assign data_out_16 = data_in_16 + bias_in[127:120];

endmodule
