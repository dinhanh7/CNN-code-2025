`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 06/03/2025 02:42:45 PM
// Design Name: 
// Module Name: Config_input_register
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


module Config_input_register(
    input clk,
    input reset_n,
    input done_block,
    input MB_done,
    input enable_block,
    output logic [15:0] IFM_C_0,
    output logic [15:0] IFM_C_layer2_0,
    output logic [15:0] IFM_W_0,
    output logic [3:0]  KERNEL_W_0,
    output logic [15:0] OFM_C_0,
    output logic [15:0] OFM_C_layer2_0,
    output logic [15:0] OFM_W_0,
    output logic [15:0] OFM_W_layer2_0,
    output logic add_signal_0,
    output logic [31:0] addr_4_0,
    output logic [31:0] base_addr_IFM_0,
    output logic [31:0] base_addr_OFM_0,
    output logic [31:0] base_addr_Weight_layer_1_0,
    output logic [31:0] base_addr_Weight_layer_2_0,
    output logic [31:0] base_addr_no_padding_0,
    output logic [6:0] num_of_line_for_pipeline_0,
    output logic [31:0] rd_addr_global_initial_0,
    output logic [31:0] size_2_c_0,
    output logic [15:0] size_3_0,
    output logic [15:0] size_6_0,
    output logic [15:0] size_IFM_0,
    output logic [16:0] size_Weight_layer_1_0,
    output logic [15:0] size_Weight_layer_2_0,
    output logic [15:0] size_change_0,
    output logic [31:0] size_row_0,
    output logic start_0,
    output logic [1:0] stride_0,
    output logic [31:0] wr_addr_global_initial_0,
    output logic [31:0] size_bias,
    output logic [2:0] block_count,
    output logic stem_3x3,
    output logic [127:0] period_c,
    output logic [31:0] addr_period,
    output logic wr_per_en,
    output logic final_led,
    output logic [2:0] state_out,
    //output logic delay_time,

    output logic done_fused_area
    );
    assign period_c = count_state;
    logic [127:0] count_state;
    logic [127:0] count_all;
    logic [11:0] delay_count;
    logic delay_time;
    logic first_time;
    logic [5:0] infer_count;
    //always_ff for output
    // always_ff @( posedge clk or negedge reset_n ) begin 
    //     if(~reset_n) begin
    //         add_signal_0 <=1;
    //         base_addr_no_padding_0 <=1888;
    //         addr_4_0 <= 9280;
    //         base_addr_IFM_0 <= 32'h61000;
    //         size_IFM_0 <= 32'h1A480;
    //         base_addr_Weight_layer_1_0 <= 32'h35840;
    //         size_Weight_layer_1_0 <= 32'h9000;
    //         base_addr_Weight_layer_2_0 <= 32'h003E840;
    //         size_Weight_layer_2_0 <= 32'h1000;
    //         base_addr_OFM_0 <= 32'h7B480;
    //         wr_addr_global_initial_0 <= -1;
    //         rd_addr_global_initial_0 <= 32'd0;
    //         //start_0 <= 1;
    //         KERNEL_W_0 <= 3;
    //         OFM_W_0 <= 56;
    //         OFM_C_0 <= 128;
    //         IFM_C_0 <= 32;
    //         IFM_W_0 <= 58;
    //         stride_0 <= 1;
    //         size_3_0 <= 348 ;
    //         size_6_0 <= 696 ;
    //         size_change_0 <= 3712;
    //         num_of_line_for_pipeline_0 <= 4;
    //         IFM_C_layer2_0 <= 128;
    //         OFM_C_layer2_0 <= 32;
    //         size_bias <= 1344;
    //         stem_3x3 <= 0;
    //     end
    //     else begin
    //         case(block_count) 
    //         0 : begin
    //             add_signal_0 <= 0;
    //             base_addr_IFM_0 <= 32'h0000_0000;
    //             base_addr_no_padding_0 <= 1888;
    //             addr_4_0 <= 20736;
    //             size_row_0 <= 112;
    //             size_2_c_0 <= 64;
    //             size_IFM_0 <= 32'h32C40;
    //             base_addr_Weight_layer_1_0 <= 32'h32C40;
    //             size_Weight_layer_1_0 <= 32'h2400;
    //             base_addr_Weight_layer_2_0 <= 32'h0035040;
    //             size_Weight_layer_2_0 <= 32'h800;
    //             base_addr_OFM_0 <= 32'h61000;
    //             wr_addr_global_initial_0 <= -1;
    //             rd_addr_global_initial_0 <= 32'd0;
    //             start_0 <= 0;
    //             //sw_index_load_mem_0 <= 0;
    //             size_3_0 <= 342 ;
    //             size_6_0 <= 1026 ;
    //             size_change_0 <= 1824;
    //             num_of_line_for_pipeline_0 <= 4;
    //             KERNEL_W_0 <= 3;
    //             OFM_W_0 <= 56;
    //             OFM_C_0 <= 64;
    //             IFM_C_0 <= 16;
    //             IFM_W_0 <= 114;
    //             stride_0 <= 2;
    //             IFM_C_layer2_0 <= 64;
    //             OFM_C_layer2_0 <= 32;
    //             OFM_W_layer2_0 <= 56;
    //         end

    //         1 : begin
    //             add_signal_0 <=1;
    //             base_addr_no_padding_0 <=1888;
    //             addr_4_0 <= 9280;
    //             base_addr_IFM_0 <= 32'h61000;
    //             size_IFM_0 <= 32'h1A480;
    //             base_addr_Weight_layer_1_0 <= 32'h35840;
    //             size_Weight_layer_1_0 <= 32'h9000;
    //             base_addr_Weight_layer_2_0 <= 32'h003E840;
    //             size_Weight_layer_2_0 <= 32'h1000;
    //             base_addr_OFM_0 <= 32'h7B480;
    //             wr_addr_global_initial_0 <= -1;
    //             rd_addr_global_initial_0 <= 32'd0;
    //             //data_load_in_global_0 <= 128'hDEADBEEF_CAFECAFE_ABCDC0DE0_12345678;
    //             //we_global_initial_0 <= 0;
    //             //load_phase <= 0;
    //             start_0 <= 1;
    //             //sw_index_load_mem_0 <= 0;
    //             KERNEL_W_0 <= 3;
    //             OFM_W_0 <= 56;
    //             OFM_C_0 <= 128;
    //             IFM_C_0 <= 32;
    //             IFM_W_0 <= 58;
    //             stride_0 <= 1;
    //             size_3_0 <= 348 ;
    //             size_6_0 <= 696 ;
    //             size_change_0 <= 3712;
    //             num_of_line_for_pipeline_0 <= 4;
    //             IFM_C_layer2_0 <= 128;
    //             OFM_C_layer2_0 <= 32;
    //         end

    //         2 : begin
    //             add_signal_0 <= 0;
    //             base_addr_no_padding_0 <=1488;
    //             size_row_0 <= 84;
    //             size_2_c_0 <= 96;
    //             base_addr_IFM_0 <= 32'h7B480;
    //             size_IFM_0 <= 32'h1A480;
    //             base_addr_Weight_layer_1_0 <= 32'h3F840;
    //             size_Weight_layer_1_0 <= 32'h9000;
    //             base_addr_Weight_layer_2_0 <= 32'h48840;
    //             size_Weight_layer_2_0 <= 32'h1800;
    //             base_addr_OFM_0 <= 32'h95900;
    //             wr_addr_global_initial_0 <= -1;
    //             rd_addr_global_initial_0 <= 32'd0;
    //             //data_load_in_global_0 <= 128'hDEADBEEF_CAFECAFE_ABCDC0DE0_12345678;
    //             //we_global_initial_0 <= 0;
    //             //load_phase <= 0;
    //             //start_0 <= 1;
    //             //sw_index_load_mem_0 <= 0;
    //             KERNEL_W_0 <= 3;
    //             OFM_W_0 <= 28;
    //             OFM_C_0 <= 128;
    //             IFM_C_0 <= 32;
    //             IFM_W_0 <= 58;
    //             stride_0 <= 2;
    //             size_3_0 <= 348 ;
    //             size_6_0 <= 1044 ;
    //             size_change_0 <= 1856;
    //             //num_of_line_for_pipeline_0 <= 4;
    //             IFM_C_layer2_0 <= 128;
    //             OFM_C_layer2_0 <= 48;
    //             OFM_W_layer2_0 <= 28;
    //         end

    //         3 : begin
    //             add_signal_0 <=1;
    //             base_addr_no_padding_0 <=1488;
    //             addr_4_0 <= 7200;
    //             base_addr_IFM_0 <= 32'h95900;
    //             size_IFM_0 <= 32'h0A8C0;
    //             base_addr_Weight_layer_1_0 <= 32'h4A040;
    //             size_Weight_layer_1_0 <=32'h14400;
    //             base_addr_Weight_layer_2_0 <= 32'h5E440;
    //             size_Weight_layer_2_0 <=  32'h2400;
    //             base_addr_OFM_0 <= 32'hA01C0;
    //             wr_addr_global_initial_0 <= -1;
    //             rd_addr_global_initial_0 <= 32'd0;
    //             //data_load_in_global_0 <= 128'hDEADBEEF_CAFECAFE_ABCDC0DE0_12345678;
    //             //we_global_initial_0 <= 0;
    //             //load_phase <= 0;
    //             //start_0 <= 1;
    //             //sw_index_load_mem_0 <= 0;
    //             KERNEL_W_0 <= 3;
    //             OFM_W_0 <= 28;
    //             OFM_C_0 <= 192;
    //             IFM_C_0 <= 48;
    //             IFM_W_0 <= 30;
    //             stride_0 <= 1;
    //             size_3_0 <= 270 ;
    //             size_6_0 <= 540 ;
    //             size_change_0 <= 2880;
    //             //num_of_line_for_pipeline_0 <= 4;
    //             IFM_C_layer2_0 <= 192;
    //             OFM_C_layer2_0 <= 48;
    //             OFM_W_layer2_0 <= 28;
    //         end

    //         4 : begin

    //             base_addr_IFM_0 <= 32'h0000_0000;
    //             base_addr_Weight_layer_1_0 <= 32'h32C40;
    //             size_Weight_layer_1_0 <= 32'h2400;
    //             size_3_0 <= 342 ;
    //             size_6_0 <= 1026 ;
    //             size_change_0 <= 1824;
    //             num_of_line_for_pipeline_0 <= 4;
    //             KERNEL_W_0 <= 3;
    //             OFM_W_0 <= 112;
    //             OFM_C_0 <= 32;
    //             IFM_C_0 <= 16;
    //             IFM_W_0 <= 226;
    //             stride_0 <= 2;
    //             stem_3x3 <= 1;

    //         end

    //         5 : begin

    //             base_addr_IFM_0 <= 32'h0000_0000;
    //             base_addr_Weight_layer_1_0 <= 32'h32C40;
    //             size_Weight_layer_1_0 <= 32'h2400;
    //             size_3_0 <= 342 ;
    //             size_6_0 <= 1026 ;
    //             size_change_0 <= 1824;
    //             num_of_line_for_pipeline_0 <= 4;
    //             KERNEL_W_0 <= 3;
    //             OFM_W_0 <= 112;
    //             OFM_C_0 <= 16;
    //             IFM_C_0 <= 32;
    //             IFM_W_0 <= 114;
    //             stride_0 <= 2;
    //             stem_3x3 <= 1;

    //         end
    //         default : begin
    //             add_signal_0 <=1;
    //             base_addr_no_padding_0 <=1888;
    //             addr_4_0 <= 9280;
    //             base_addr_IFM_0 <= 32'h61000;
    //             size_IFM_0 <= 32'h1A480;
    //             base_addr_Weight_layer_1_0 <= 32'h35840;
    //             size_Weight_layer_1_0 <= 32'h9000;
    //             base_addr_Weight_layer_2_0 <= 32'h003E840;
    //             size_Weight_layer_2_0 <= 32'h1000;
    //             base_addr_OFM_0 <= 32'h7B480;
    //             wr_addr_global_initial_0 <= -1;
    //             rd_addr_global_initial_0 <= 32'd0;
    //             //start_0 <= 1;
    //             KERNEL_W_0 <= 3;
    //             OFM_W_0 <= 56;
    //             OFM_C_0 <= 128;
    //             IFM_C_0 <= 32;
    //             IFM_W_0 <= 58;
    //             stride_0 <= 1;
    //             size_3_0 <= 348 ;
    //             size_6_0 <= 696 ;
    //             size_change_0 <= 3712;
    //             num_of_line_for_pipeline_0 <= 4;
    //             IFM_C_layer2_0 <= 128;
    //             OFM_C_layer2_0 <= 32;
    //         end
    //         endcase
    //     end
    // end
    reg [2:0] curr_state, next_state;
    parameter IDLE         = 3'b000;
    parameter STEM         = 3'b001;
    parameter PROJ_1B      = 3'b010;
    parameter BLOCK_2A     = 3'b011;
    parameter BLOCK_2B     = 3'b100;
    parameter BLOCK_3A     = 3'b101;
    parameter BLOCK_3B     = 3'b110;
    assign state_out = curr_state;
    //parameter DELAY_TIME   = 3'b111;
    // always_ff @( posedge clk or negedge reset_n ) begin
    //     if(~reset_n) begin
    //         block_count <= 3;
    //         delay_count <= 0;
    //         delay_time <= 1;
    //         first_time <= 1;
    //         done_fused_area <= 0;
    //     end
    //     else begin
    //         if(done_block) begin
    //             delay_time <= 1;
    //         end
    //         if(delay_time) begin
    //             delay_count <= delay_count + 1;
    //         end
    //         //change_data (temporary methods)
    //         if(delay_count == 500) begin
    //             block_count <= block_count + 1;
    //             if((block_count) == 3) begin
    //                 if(~first_time) done_fused_area <= 1; 
    //                 first_time <= 0;
    //             end
    //         end
    //         else done_fused_area <= 0; 
    //         if(delay_count == 1000) begin
    //             delay_time <= 0;
    //             delay_count <= 0;
    //             start_0 <= 1;
    //         end
    //         else begin
    //             start_0 <= 0;
    //         end
    //     end
    // end
always_ff@(posedge clk or negedge reset_n) begin
    if(~reset_n) begin
        curr_state <= 0;
    end
    else begin
        curr_state <= next_state;
    end
end


always_comb begin
    //next_state = STEM;
    unique case(curr_state)
        
        // ST_IDLE to ...
        IDLE : begin
        if(enable_block) begin
            if(delay_count == 500) begin
                case(block_count) 
                    0: begin 
                        if(infer_count < 2 || MB_done  )next_state = STEM;
                        else next_state = IDLE ;
                    end
                    1: next_state = PROJ_1B;
                    2: next_state = BLOCK_2A;
                    3: next_state = BLOCK_2B;
                    4: next_state = BLOCK_3A;
                    5: next_state = BLOCK_3B;
                    default : next_state = BLOCK_2A;
                endcase
            end
            else next_state = IDLE ;
        end
        else next_state = IDLE;
        end

        // ST_START_BIT
        STEM : begin
            if(done_block) next_state = IDLE;
            else next_state = STEM;
        end

        PROJ_1B : begin
            if(done_block) next_state = IDLE;
            else next_state = PROJ_1B;
        end

        BLOCK_2A : begin
            if(done_block) next_state = IDLE;
            else next_state = BLOCK_2A;
        end

        BLOCK_2B : begin
            if(done_block) next_state = IDLE;
            else next_state = BLOCK_2B;
        end

        BLOCK_3A : begin
            if(done_block) next_state = IDLE;
            else next_state = BLOCK_3A;
        end

        BLOCK_3B : begin
            next_state = BLOCK_3B;
        end
        default : next_state = IDLE;
    endcase
end

 always_ff@(posedge clk or negedge reset_n) begin
        if(~reset_n) begin
               block_count <= 0;
               delay_count <= 0;
               delay_time <= 1;
               first_time <= 1;
               done_fused_area <= 0;
               start_0 <= 0;
               infer_count <= 0;
                add_signal_0 <=1;
                base_addr_no_padding_0 <=1888;
                addr_4_0 <= 9280;
                base_addr_IFM_0 <= 32'h61000;
                size_IFM_0 <= 32'h1A480;
                base_addr_Weight_layer_1_0 <= 32'h35840;
                size_Weight_layer_1_0 <= 32'h9000;
                base_addr_Weight_layer_2_0 <= 32'h003E840;
                size_Weight_layer_2_0 <= 32'h1000;
                base_addr_OFM_0 <= 32'h7B480;
                wr_addr_global_initial_0 <= -1;
                rd_addr_global_initial_0 <= 32'd0;
                //start_0 <= 1;
                KERNEL_W_0 <= 3;
                OFM_W_layer2_0 <= 112;
                size_row_0 <= 112;
                size_2_c_0 <= 64;
                OFM_W_0 <= 56;
                OFM_C_0 <= 128;
                IFM_C_0 <= 32;
                IFM_W_0 <= 58;
                stride_0 <= 1;
                size_3_0 <= 348 ;
                size_6_0 <= 696 ;
                size_change_0 <= 3712;
                num_of_line_for_pipeline_0 <= 4;
                IFM_C_layer2_0 <= 128;
                OFM_C_layer2_0 <= 32;
                size_bias <= 160;
                stem_3x3 <= 0;
                count_all <= 0;
                count_state <= 0;
                addr_period <= 32'hD000_8000;
                final_led <= 0;
        end
        else begin
            unique case(curr_state)

            IDLE: begin
                if(next_state == IDLE) begin
                    delay_count <= delay_count + 1;
                    if(delay_count == 1000) delay_count <= 0;
                   // count_all <= 0;
                end
                else begin
                    addr_period = addr_period + 16;
                    if(block_count == 7 || block_count < 5)
                    block_count <= block_count + 1;
                    else block_count <= 0;
                    delay_count <= 0;
                    delay_time <= 1;
                end
                if(next_state == STEM) 
                begin 
                    infer_count <= infer_count + 1;
                    if(infer_count) done_fused_area <= 0;
                end 
            end

            STEM: begin
                final_led <= 1;
                count_state <= count_state + 1;
                if(delay_time) begin
                    delay_count <= delay_count + 1;
                end
                if(delay_count == 499) begin
                    wr_per_en <= 1;
                end 
                if(delay_count == 500) begin
                    start_0 <= 1;
                    delay_count <= 0;
                    delay_time <= 0;
                    wr_per_en <= 0;
                    count_state <= 0;
                end
                else begin
                    //delay_time <= 0;
                    start_0 <= 0;
                end
                    base_addr_IFM_0 <= 32'h9000_0000;
                    base_addr_Weight_layer_1_0 <= 32'h900C_7840;
                    size_Weight_layer_1_0 <= 32'h1200;
                    base_addr_Weight_layer_2_0 <= 32'h900C_8A40;
                    size_Weight_layer_2_0 <= 0;
                    size_3_0 <= 678 ;
                    size_6_0 <= 2034 ;
                    size_change_0 <= 3616;
                    base_addr_OFM_0 <= 32'h9000_0000;
                    num_of_line_for_pipeline_0 <= 4;
                    KERNEL_W_0 <= 3;
                    OFM_W_0 <= 112;
                    OFM_C_0 <= 32;
                    IFM_C_0 <= 16;
                    IFM_W_0 <= 226;
                    stride_0 <= 2;
                    stem_3x3 <= 1;
                    //IFM_C_layer2_0 <= 128;
                    OFM_C_layer2_0 <= 32;
                    OFM_W_layer2_0 <= 112; 
                    add_signal_0 <=0;
                    size_bias <= 160;
                    if(infer_count < 2) done_fused_area <= 1;
                end
             
            PROJ_1B: begin
                count_state <= count_state + 1;
                if(delay_time) begin
                    delay_count <= delay_count + 1;
                end
                if(delay_count == 499) begin
                    wr_per_en <= 1;
                end 
                if(delay_count == 500) begin
                    start_0 <= 1;
                    delay_count <= 0;
                    delay_time <= 0;
                    wr_per_en <= 0;
                    count_state <= 0;
                end
                else begin
                    //delay_time <= 0;
                    start_0 <= 0;
                end
                    base_addr_IFM_0 <= 32'h8000_0000;
                    base_addr_Weight_layer_1_0 <= 32'h900C_8A60;
                    base_addr_Weight_layer_2_0 <= 32'h900C_9C60;
                    size_Weight_layer_1_0 <= 32'h1200;
                    size_3_0 <= 684 ;
                    size_6_0 <= 1368 ;
                    size_change_0 <= 7296 ;
                    num_of_line_for_pipeline_0 <= 4;
                    base_addr_OFM_0 <= 32'h8006_6000;
                    KERNEL_W_0 <= 3;
                    OFM_W_0 <= 112;
                    OFM_C_0 <= 16;
                    IFM_C_0 <= 32;
                    IFM_W_0 <= 114;
                    stride_0 <= 1;
                    stem_3x3 <= 1;
                    add_signal_0 <=0;
                    size_bias <= 160;
                    OFM_C_layer2_0 <= 16;
                end

            BLOCK_2A: begin
                count_state <= count_state + 1;
                if(delay_time) begin
                    delay_count <= delay_count + 1;
                end
                if(delay_count == 499) begin
                    wr_per_en <= 1;
                end 
                if(delay_count == 500) begin
                    start_0 <= 1;
                    delay_count <= 0;
                    delay_time <= 0;
                    wr_per_en <= 0;
                    count_state <= 0;
                end
                else begin
                    //delay_time <= 0;
                    start_0 <= 0;
                end
                    add_signal_0 <= 0;
                    base_addr_IFM_0 <= 32'h8006_6000;
                    base_addr_no_padding_0 <= 1888;
                    addr_4_0 <= 20736;
                    size_row_0 <= 112;
                    size_2_c_0 <= 64;
                    size_IFM_0 <= 32'h32C40;
                    base_addr_Weight_layer_1_0 <= 32'h900C_9C70;
                    size_Weight_layer_1_0 <= 32'h2400;
                    base_addr_Weight_layer_2_0 <= 32'h900C_C070;
                    size_Weight_layer_2_0 <= 32'h800;
                    base_addr_OFM_0 <= 32'h8009_9000;
                    wr_addr_global_initial_0 <= -1;
                    rd_addr_global_initial_0 <= 32'd0;
                    //start_0 <= 0;
                    //sw_index_load_mem_0 <= 0;
                    size_3_0 <= 342 ;
                    size_6_0 <= 1026 ;
                    size_change_0 <= 1824;
                    num_of_line_for_pipeline_0 <= 4;
                    KERNEL_W_0 <= 3;
                    OFM_W_0 <= 56;
                    OFM_C_0 <= 64;
                    IFM_C_0 <= 16;
                    IFM_W_0 <= 114;
                    stride_0 <= 2;
                    IFM_C_layer2_0 <= 64;
                    OFM_C_layer2_0 <= 32;
                    OFM_W_layer2_0 <= 56;  
                    stem_3x3 <= 0;                    
                end

            BLOCK_2B: begin
                count_state <= count_state + 1;
                if(delay_time) begin
                    delay_count <= delay_count + 1;
                end
                if(delay_count == 499) begin
                    wr_per_en <= 1;
                end 
                if(delay_count == 500) begin
                    start_0 <= 1;
                    delay_count <= 0;
                    delay_time <= 0;
                    wr_per_en <= 0;
                    count_state <= 0;
                end
                else begin
                    //delay_time <= 0;
                    start_0 <= 0;
                end
                    add_signal_0 <=1;
                    base_addr_no_padding_0 <=1888;
                    addr_4_0 <= 9280;
                    base_addr_IFM_0 <= 32'h8009_9000;
                    size_IFM_0 <= 32'h1A480;
                    base_addr_Weight_layer_1_0 <= 32'h900C_C8D0;
                    size_Weight_layer_1_0 <= 32'h9000;
                    base_addr_Weight_layer_2_0 <= 32'h900D_58D0;
                    size_Weight_layer_2_0 <= 32'h1000;
                    base_addr_OFM_0 <= 32'h800B_4000;
                    wr_addr_global_initial_0 <= -1;
                    rd_addr_global_initial_0 <= 32'd0;
                    //data_load_in_global_0 <= 128'hDEADBEEF_CAFECAFE_ABCDC0DE0_12345678;
                    //we_global_initial_0 <= 0;
                    //load_phase <= 0;
                    //start_0 <= 1;
                    //sw_index_load_mem_0 <= 0;
                    KERNEL_W_0 <= 3;
                    OFM_W_0 <= 56;
                    OFM_C_0 <= 128;
                    IFM_C_0 <= 32;
                    IFM_W_0 <= 58;
                    stride_0 <= 1;
                    size_3_0 <= 348 ;
                    size_6_0 <= 696 ;
                    size_change_0 <= 3712;
                    num_of_line_for_pipeline_0 <= 4;
                    IFM_C_layer2_0 <= 128;
                    OFM_C_layer2_0 <= 32;
                end

            BLOCK_3A: begin
                final_led <= 0;
                count_state <= count_state + 1;
                if(delay_time) begin
                    delay_count <= delay_count + 1;
                end
                if(delay_count == 499) begin
                    wr_per_en <= 1;
                end 
                if(delay_count == 500) begin
                    start_0 <= 1;
                    delay_count <= 0;
                    delay_time <= 0;
                    wr_per_en <= 0;
                    count_state <= 0;
                end
                else begin
                    //delay_time <= 0;
                    start_0 <= 0;
                end
                    add_signal_0 <= 0;
                    base_addr_no_padding_0 <=1488;
                    size_row_0 <= 84;
                    size_2_c_0 <= 96;
                    base_addr_IFM_0 <= 32'h800B_4000;
                    size_IFM_0 <= 32'h1A480;
                    base_addr_Weight_layer_1_0 <= 32'h900D_6970;
                    size_Weight_layer_1_0 <= 32'h9000;
                    base_addr_Weight_layer_2_0 <= 32'h900D_F970;
                    size_Weight_layer_2_0 <= 32'h1800;
                    base_addr_OFM_0 <= 32'h800C_F520;
                    wr_addr_global_initial_0 <= -1;
                    rd_addr_global_initial_0 <= 32'd0;
                    //data_load_in_global_0 <= 128'hDEADBEEF_CAFECAFE_ABCDC0DE0_12345678;
                    //we_global_initial_0 <= 0;
                    //load_phase <= 0;
                    //start_0 <= 1;
                    //sw_index_load_mem_0 <= 0;
                    KERNEL_W_0 <= 3;
                    OFM_W_0 <= 28;
                    OFM_C_0 <= 128;
                    IFM_C_0 <= 32;
                    IFM_W_0 <= 58;
                    stride_0 <= 2;
                    size_3_0 <= 348 ;
                    size_6_0 <= 1044 ;
                    size_change_0 <= 1856;
                    //num_of_line_for_pipeline_0 <= 4;
                    IFM_C_layer2_0 <= 128;
                    OFM_C_layer2_0 <= 48;
                    OFM_W_layer2_0 <= 28;
                end

            BLOCK_3B : begin
                count_state <= count_state + 1;
                    if(delay_time) begin
                        delay_count <= delay_count + 1;
                    end
                    if(delay_count == 499) begin
                    wr_per_en <= 1;
                end 
                if(delay_count == 500) begin
                    start_0 <= 1;
                    delay_count <= 0;
                    delay_time <= 0;
                    wr_per_en <= 0;
                    count_state <= 0;
                end
                    else begin
                        //delay_time <= 0;
                        start_0 <= 0;
                    end
                    add_signal_0 <=1;
                    base_addr_no_padding_0 <=1488;
                    addr_4_0 <= 7200;
                    base_addr_IFM_0 <= 32'h800C_F520;
                    size_IFM_0 <= 32'h0A8C0;
                    base_addr_Weight_layer_1_0 <= 32'h900E_1220;
                    size_Weight_layer_1_0 <=32'h14400;
                    base_addr_Weight_layer_2_0 <= 32'h900F_5620;
                    size_Weight_layer_2_0 <=  32'h2400;
                    base_addr_OFM_0 <= 32'h800D_A500;
                    wr_addr_global_initial_0 <= -1;
                    rd_addr_global_initial_0 <= 32'd0;
                    //data_load_in_global_0 <= 128'hDEADBEEF_CAFECAFE_ABCDC0DE0_12345678;
                    //we_global_initial_0 <= 0;
                    //load_phase <= 0;
                    //start_0 <= 1;
                    //sw_index_load_mem_0 <= 0;
                    KERNEL_W_0 <= 3;
                    OFM_W_0 <= 28;
                    OFM_C_0 <= 192;
                    IFM_C_0 <= 48;
                    IFM_W_0 <= 30;
                    stride_0 <= 1;
                    size_3_0 <= 270 ;
                    size_6_0 <= 540 ;
                    size_change_0 <= 2880;
                    //num_of_line_for_pipeline_0 <= 4;
                    IFM_C_layer2_0 <= 192;
                    OFM_C_layer2_0 <= 48;
                    OFM_W_layer2_0 <= 28;
                    size_bias <= 240;
                end
                endcase
            end
        end 

endmodule
