`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 06/04/2025 09:54:19 PM
// Design Name: 
// Module Name: Hswish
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

module Hswish (
    input clk,
    input reset_n,
    input signed [15:0] OFM,
    output  logic signed  [7:0] OFM_active
);
logic signed [15:0] OFM_q;
logic signed [15:0] IFM_tmp;
wire signed [15:0] IFM_active;
logic signed [15:0] OFM_active_q;
logic signed [15:0] OFM_active_q_1;
logic signed [15:0] OFM_active_q_2;
logic signed [15:0] OFM_q_1;
ReLU6 Relu6_inst(
   .clk(clk),
   .reset_n(reset_n),
   .OFM(IFM_tmp),
   .OFM_active(IFM_active)
);
always_ff @( posedge clk or negedge reset_n ) begin 
    if(~reset_n) begin
        OFM_active_q <= 0;
        IFM_tmp <= 0;       
        OFM_q <= 0;
        OFM_q_1 <= 0;
        OFM_active_q_1 <= 0;
    end
    else begin
        OFM_q <= OFM;


        OFM_active_q_1 <= ($signed(OFM_q) * 8'sh0B + 32) >>> 6;
        OFM_q_1 <= OFM_q;
        if(IFM_active == 384 ) OFM_active_q <= OFM_q_1; //384 ==6
        else OFM_active_q <= (OFM_active_q_1 * IFM_active + 32) >>> 6 ;
        IFM_tmp <= OFM + 192;
    end
end
always_comb begin 
if((OFM_active_q >>> 3) > 127 ) OFM_active = 127;
        else 
            if((OFM_active_q >>> 3) < -128) OFM_active = -128;
            else OFM_active = (OFM_active_q)>>> 3;
end
//assign OFM_active = OFM_q; // IFM_active * OFM * 8'h15
endmodule
