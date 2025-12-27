`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 06/01/2025 05:13:46 PM
// Design Name: 
// Module Name: Add_layer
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


module Add_layer(
    input clk,
    input reset_n,
    input signed [127:0] data_out_k,
    input logic [31:0] addr_write,
    input logic signed [127:0] data_read,
    input logic valid,
    input add_signal,
    input [31:0] base_addr,
    input [31:0] addr_4,
    input [31:0] size_row,
    input [31:0] size_2_c,
    
    output logic start_write,
    output logic [31:0] addr_write_out,
    output logic [31:0] addr_read,
    output logic reset_addr,
    output logic signed [127:0] data_out,
    output logic done_add_row

    );
    logic [10:0] addr_count;
    always_ff @( posedge clk or negedge reset_n ) begin
        if(~reset_n) begin
            start_write <= 0;
            addr_write_out <= 0;
            data_out <= 0;
            addr_read <= 1888;
            reset_addr <= 1;
            addr_count <= 0;
            done_add_row <= 0;
        end
        else begin
            start_write <= valid;
            
            if(valid) begin
                
                if(add_signal) begin
                    data_out[7:0]    <= data_read[7:0]    + data_out_k[7:0];
                    data_out[15:8]   <= data_read[15:8]   + data_out_k[15:8];
                    data_out[23:16]  <= data_read[23:16]  + data_out_k[23:16];
                    data_out[31:24]  <= data_read[31:24]  + data_out_k[31:24];
                    data_out[39:32]  <= data_read[39:32]  + data_out_k[39:32];
                    data_out[47:40]  <= data_read[47:40]  + data_out_k[47:40];
                    data_out[55:48]  <= data_read[55:48]  + data_out_k[55:48];
                    data_out[63:56]  <= data_read[63:56]  + data_out_k[63:56];
                    data_out[71:64]  <= data_read[71:64]  + data_out_k[71:64];
                    data_out[79:72]  <= data_read[79:72]  + data_out_k[79:72];
                    data_out[87:80]  <= data_read[87:80]  + data_out_k[87:80];
                    data_out[95:88]  <= data_read[95:88]  + data_out_k[95:88];
                    data_out[103:96] <= data_read[103:96] + data_out_k[103:96];
                    data_out[111:104]<= data_read[111:104]+ data_out_k[111:104];
                    data_out[119:112]<= data_read[119:112]+ data_out_k[119:112];
                    data_out[127:120]<= data_read[127:120]+ data_out_k[127:120];
                    addr_count <= addr_count + 1;
                    if(addr_count < size_row - 1) begin
                        addr_read <= addr_read + 16;
                        done_add_row <= 0;
                    end 
                    else begin
                        addr_read <= addr_read + size_2_c + 16;
                        addr_count <= 0;
                        done_add_row <= 1;
                    end
                end
                else begin
                    data_out <= data_out_k;
                    addr_read <= base_addr;
                    done_add_row <= 1;
                end
                addr_write_out <= addr_write;
            end
            if(addr_read > addr_4) addr_read <= base_addr;
        end
    end
endmodule
