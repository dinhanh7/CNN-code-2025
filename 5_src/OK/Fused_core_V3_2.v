module Fused_core_V3_2 #
(
		// Users to add parameters here

		// User parameters ends
		// Do not modify the parameters beyond this line


		// Parameters of Axi Master Bus Interface M00_AXI
		parameter  C_M00_AXI_TARGET_SLAVE_BASE_ADDR	= 32'h40000000,
		parameter integer C_M00_AXI_BURST_LEN	= 16,
		parameter integer C_M00_AXI_ID_WIDTH	= 1,
		parameter integer C_M00_AXI_ADDR_WIDTH	= 32,
		parameter integer C_M00_AXI_DATA_WIDTH	= 128,
		parameter integer C_M00_AXI_AWUSER_WIDTH	= 0,
		parameter integer C_M00_AXI_ARUSER_WIDTH	= 0,
		parameter integer C_M00_AXI_WUSER_WIDTH	= 0,
		parameter integer C_M00_AXI_RUSER_WIDTH	= 0,
		parameter integer C_M00_AXI_BUSER_WIDTH	= 0
	)(

    input clk,
    input reset_n,
    input MB_done,
    input enable_block,
    // input [31:0] base_addr_IFM,
    // input [31:0] size_IFM,
    // input [31:0] base_addr_Weight_layer_1,
    // input [31:0] size_Weight_layer_1,
    // input [31:0] base_addr_Weight_layer_2,
    // input [31:0] size_Weight_layer_2,
    // input [31:0] base_addr_OFM,
    // input [31:0] wr_addr_global_initial,
    // input [31:0] rd_addr_global_initial,
    //input [127:0] data_load_in_global,
    //input we_global_initial,
    //input start,
    //input load_phase,


    //size of Fused 

    // input  wire [3:0] KERNEL_W,
    // input  wire [15:0] OFM_W,
    // input  wire [15:0] OFM_C,
    // input  wire [15:0] IFM_C,
    // input  wire [15:0] IFM_W,
    // input wire [15:0] size_3,
    // input wire [15:0] size_6,
    // input wire [15:0] size_change,
    // input wire [6:0] num_of_line_for_pipeline,
    // input  wire [1:0] stride,
    // input add_signal,
    
    // input  wire [15:0] IFM_C_layer2,
    // input  wire [15:0] OFM_C_layer2,
    // input  wire [15:0] OFM_W_layer2,
    input wire  m00_axi_init_axi_txn,
    output wire  m00_axi_txn_done,
    output wire  m00_axi_error,
    input wire  m00_axi_aclk,
    input wire  m00_axi_aresetn,
    output wire [C_M00_AXI_ID_WIDTH-1 : 0] m00_axi_awid,
    output wire [C_M00_AXI_ADDR_WIDTH-1 : 0] m00_axi_awaddr,
    output wire [7 : 0] m00_axi_awlen,
    output wire [2 : 0] m00_axi_awsize,
    output wire [1 : 0] m00_axi_awburst,
    output wire  m00_axi_awlock,
    output wire [3 : 0] m00_axi_awcache,
    output wire [2 : 0] m00_axi_awprot,
    output wire [3 : 0] m00_axi_awqos,
    output wire [C_M00_AXI_AWUSER_WIDTH-1 : 0] m00_axi_awuser,
    output wire  m00_axi_awvalid,
    input wire  m00_axi_awready,
    output wire [C_M00_AXI_DATA_WIDTH-1 : 0] m00_axi_wdata,
    output wire [C_M00_AXI_DATA_WIDTH/8-1 : 0] m00_axi_wstrb,
    output wire  m00_axi_wlast,
    output wire [C_M00_AXI_WUSER_WIDTH-1 : 0] m00_axi_wuser,
    output wire  m00_axi_wvalid,
    input wire  m00_axi_wready,
    input wire [C_M00_AXI_ID_WIDTH-1 : 0] m00_axi_bid,
    input wire [1 : 0] m00_axi_bresp,
    input wire [C_M00_AXI_BUSER_WIDTH-1 : 0] m00_axi_buser,
    input wire  m00_axi_bvalid,
    output wire  m00_axi_bready,
    output wire [C_M00_AXI_ID_WIDTH-1 : 0] m00_axi_arid,
    output wire [C_M00_AXI_ADDR_WIDTH-1 : 0] m00_axi_araddr,
    output wire [7 : 0] m00_axi_arlen,
    output wire [2 : 0] m00_axi_arsize,
    output wire [1 : 0] m00_axi_arburst,
    output wire  m00_axi_arlock,
    output wire [3 : 0] m00_axi_arcache,
    output wire [2 : 0] m00_axi_arprot,
    output wire [3 : 0] m00_axi_arqos,
    output wire [C_M00_AXI_ARUSER_WIDTH-1 : 0] m00_axi_aruser,
    output wire  m00_axi_arvalid,
    input wire  m00_axi_arready,
    input wire [C_M00_AXI_ID_WIDTH-1 : 0] m00_axi_rid,
    input wire [C_M00_AXI_DATA_WIDTH-1 : 0] m00_axi_rdata,
    input wire [1 : 0] m00_axi_rresp,
    input wire  m00_axi_rlast,
    input wire [C_M00_AXI_RUSER_WIDTH-1 : 0] m00_axi_ruser,
    input wire  m00_axi_rvalid,
    output wire  m00_axi_rready,
    output wire data_out_reg_fused_check,
    output final_led,
    // input logic [31:0] base_addr_no_padding,
    // input [31:0] addr_4,
    // input [31:0] size_row,
    // input [31:0] size_2_c,
    output done_area
    
);
    logic [2:0] state_out;
    logic [127:0] period_c;
    logic [31:0] addr_period;
    logic wr_per_en;
    logic [31:0] wr_addr_global_ctl;
    logic [31:0] rd_addr_global_ctl;
    logic we_global_ctl;
    logic [31:0] wr_addr_global;
    logic [31:0] rd_addr_global;
    logic we_global;
    wire  valid_dram ;
    wire [127:0] data_out ;
    //wire for Weight connect to PE_1x1 from BRAM
    logic [127:0] Weight_0_n_state;
    logic [127:0] Weight_1_n_state;
    logic [127:0] Weight_2_n_state;
    logic [127:0] Weight_3_n_state;
    logic [31:0] addr_ram_next_rd;
    logic [31:0] addr_w_n_state;
    logic done_tensor;
    logic [31:0] wr_addr_fused;
    logic [31:0] rd_addr_fused;
    logic [21:0] we_fused;
    //Write to PE_cluster
    wire [15:0]  OFM_0;
    wire [15:0]  OFM_1;
    wire [15:0]  OFM_2;
    wire [15:0]  OFM_3;
    wire [15:0]  OFM_4;
    wire [15:0]  OFM_5;
    wire [15:0]  OFM_6;
    wire [15:0]  OFM_7;
    wire [15:0]  OFM_8;
    wire [15:0]  OFM_9;
    wire [15:0]  OFM_10;
    wire [15:0]  OFM_11;
    wire [15:0]  OFM_12;
    wire [15:0]  OFM_13;
    wire [15:0]  OFM_14;
    wire [15:0]  OFM_15;
    wire [15:0]  OFM_16;
    logic [31:0] addr_IFM;
    logic [31:0] addr_IFM_filter;
    logic [19:0] addr_w;
    logic [127:0] IFM_data;
    //logic [31:0] IFM_data_q;
    logic [127:0] Weight_0;
    logic [127:0] Weight_1;
    logic [127:0] Weight_2;
    logic [127:0] Weight_3;
    logic [127:0] Weight_4;
    logic [127:0] Weight_5;
    logic [127:0] Weight_6;
    logic [127:0] Weight_7;
    logic [127:0] Weight_8;
    logic [127:0] Weight_9;
    logic [127:0] Weight_10;
    logic [127:0] Weight_11;
    logic [127:0] Weight_12;
    logic [127:0] Weight_13;
    logic [127:0] Weight_14;
    logic [127:0] Weight_15; 
    wire [127:0] out_BRAM_CONV;
    wire        wr_data_valid;
    logic [15:0] done_window_for_PE_cluster;
    logic [15:0] PE_reset_1;
    logic [15:0] PE_reset_2;
    logic [15:0] PE_reset_3;
    logic [15:0] PE_reset_4;
    logic [15:0] PE_reset_5;
    logic [15:0] PE_reset_6;
    logic [15:0] PE_reset_7;
    logic [15:0] PE_reset_8;
    logic [15:0] PE_reset_9;
     wire [15:0] finish_for_PE_cluster;
    wire        done_window_one_bit;
    logic        done_window_one_bit_1;
    logic        done_window_one_bit_2;
    logic        done_window_one_bit_3;
    logic        done_window_one_bit_4;
    logic        done_window_one_bit_5;
    logic        done_window_one_bit_6;
    logic        done_window_one_bit_7;
    logic        done_window_one_bit_8;
    logic        done_window_one_bit_9;
    wire        finish_for_PE;
    logic        valid_1;
    logic        valid_2;
    logic        valid_3;
    logic        valid_4;
    logic        valid_5;
    logic        valid_6;
    logic        valid_7;
    logic        valid_8;
    logic        valid_9;

    // wire [7:0] count_for_a_OFM_o;
    
    wire        addr_valid;
    wire [7:0]  tile;
    wire        cal_start_ctl;
    // wire        wr_rd_req_IFM;
    // wire        wr_rd_req_Weight;
    // wire [31:0] wr_addr_Weight;
    // wire [31:0] wr_addr_IFM;

    // wire data_mux and register for pipeline
    wire [3:0] PE_reset_n_state_wire;
    logic [3:0] PE_reset_n_state_wire_1;
    logic [3:0] PE_reset_n_state_wire_2;
    logic [3:0] PE_reset_n_state_wire_3;
    logic [3:0] PE_reset_n_state_wire_4;
    logic [3:0] PE_reset_n_state_wire_5;
    logic [3:0] PE_reset_n_state_wire_6;
    
    wire [7:0]  OFM_n_CONV_0;
    wire [7:0]  OFM_n_CONV_1;
    wire [7:0]  OFM_n_CONV_2;
    wire [7:0]  OFM_n_CONV_3;
    wire [7:0]  OFM_n_CONV_4;
    wire [7:0]  OFM_n_CONV_5;
    wire [7:0]  OFM_n_CONV_6;
    wire [7:0]  OFM_n_CONV_7;
    wire [7:0]  OFM_n_CONV_8;
    wire [7:0]  OFM_n_CONV_9;
    wire [7:0]  OFM_n_CONV_10;
    wire [7:0]  OFM_n_CONV_11;
    wire [7:0]  OFM_n_CONV_12;
    wire [7:0]  OFM_n_CONV_13;
    wire [7:0]  OFM_n_CONV_14;
    wire [7:0]  OFM_n_CONV_15;
    wire [7:0]  OFM_n_CONV_16;
    wire [15:0] valid;

    logic [15:0]  OFM_bias_0;
    logic [15:0]  OFM_bias_1;
    logic [15:0]  OFM_bias_2;
    logic [15:0]  OFM_bias_3;
    logic [15:0]  OFM_bias_4;
    logic [15:0]  OFM_bias_5;
    logic [15:0]  OFM_bias_6;
    logic [15:0]  OFM_bias_7;
    logic [15:0]  OFM_bias_8;
    logic [15:0]  OFM_bias_9;
    logic [15:0]  OFM_bias_10;
    logic [15:0]  OFM_bias_11;
    logic [15:0]  OFM_bias_12;
    logic [15:0]  OFM_bias_13;
    logic [15:0]  OFM_bias_14;
    logic [15:0]  OFM_bias_15;

    logic [7:0]  OFM_active_0;
    logic [7:0]  OFM_active_1;
    logic [7:0]  OFM_active_2;
    logic [7:0]  OFM_active_3;
    logic [7:0]  OFM_active_4;
    logic [7:0]  OFM_active_5;
    logic [7:0]  OFM_active_6;
    logic [7:0]  OFM_active_7;
    logic [7:0]  OFM_active_8;
    logic [7:0]  OFM_active_9;
    logic [7:0]  OFM_active_10;
    logic [7:0]  OFM_active_11;
    logic [7:0]  OFM_active_12;
    logic [7:0]  OFM_active_13;
    logic [7:0]  OFM_active_14;
    logic [7:0]  OFM_active_15;
    logic [7:0]  OFM_active_16;
    logic [31:0] base_addr =0;
    logic  [127:0] data_out_global_BRAM;
    logic [127:0] data_write_pipeline_bram;

    //output fused signal
    logic [15:0] OFM_0_n_state;
    logic [15:0] OFM_1_n_state;
    logic [15:0] OFM_2_n_state;
    logic [15:0] OFM_3_n_state;
    logic done_compute;
    //controller 1x1 add signal 
    logic [3:0] PE_finish_PE_cluster1x1;
    logic [3:0] PE_finish_PE_cluster1x1_1;
    logic [3:0] PE_finish_PE_cluster1x1_2;
    logic [3:0] PE_finish_PE_cluster1x1_3;
    logic [3:0] PE_finish_PE_cluster1x1_4;
    logic [3:0] PE_finish_PE_cluster1x1_5;
    logic [3:0] PE_finish_PE_cluster1x1_6;

    //global signal
    logic [127:0] store_in_global_RAM;
    logic [127:0] data_in_global;

    //register fused
    logic [127:0] data_out_reg_fused;
    logic we_out_reg_fused;
    logic ready_delay;
    logic [31:0] addr_read ;

    wire [15:0] col_index_OFM;

    logic valid_addr;
    logic [31:0] addr_read_IFM_add;
    logic [31:0] addr_write_out;
    logic [127:0] data_read_IFM_add;
    logic [127:0] data_out_global;
    wire  start_write;
    logic done_add_row;

    logic [31:0] base_addr_IFM;
    logic [15:0] size_IFM;
    logic [31:0] base_addr_Weight_layer_1;
    logic [16:0] size_Weight_layer_1;
    logic [31:0] base_addr_Weight_layer_2;
    logic [15:0] size_Weight_layer_2;
    logic [31:0] size_bias;
    logic [31:0] base_addr_OFM;
    logic [31:0] wr_addr_global_initial;
    logic [31:0] rd_addr_global_initial;
    logic [2:0] block_count;

    wire [3:0] KERNEL_W;
    wire [15:0] OFM_W;
    wire [15:0] OFM_C;
    wire [15:0] IFM_C;
    wire [15:0] IFM_W;
    wire [15:0] size_3;
    wire [15:0] size_6;
    wire [15:0] size_change;
    wire [6:0] num_of_line_for_pipeline;
    wire [1:0] stride;
    logic add_signal;
    logic [31:0] base_addr_no_padding;
    logic [31:0] addr_4;
    logic [31:0] size_row;
    logic [31:0] size_2_c;
    wire [15:0] IFM_C_layer2;
    wire [15:0] OFM_C_layer2;
    wire [15:0] OFM_W_layer2;

    logic [31:0] addr_bias;
    logic [31:0] addr_bias_layer_2;
    logic [127:0] bias_in;
    logic [127:0] bias_in_layer_2;
    logic [15:0] OFM_0_n_state_bias;
    logic [15:0] OFM_1_n_state_bias;
    logic [15:0] OFM_2_n_state_bias;
    logic [15:0] OFM_3_n_state_bias;
    logic stem_3x3;
    logic axi_write;
    logic [127:0] axi_data_in;

    logic start_write_total;
    logic [31:0] addr_write_out_s;
    logic [127:0] data_out_global_s;


    	assign  m00_axi_txn_done = 0 ;
		assign  m00_axi_error = 0;
        assign  m00_axi_awid = 0;
        assign  m00_axi_awlen = 0;
		assign  m00_axi_awsize = 3'b100;
		assign  m00_axi_awburst = 1;
        assign  m00_axi_awlock = 0;
		assign  m00_axi_awcache = 0;
		assign  m00_axi_awprot = 0;
		assign  m00_axi_awqos = 0;
		assign  m00_axi_awuser = 1;
        assign  m00_axi_wstrb = 16'b1111_1111_1111_1111;
        assign  m00_axi_wuser = 0;
        assign  m00_axi_arid = 0;
        assign  m00_axi_arlen = 127;
		assign  m00_axi_arsize = 3'b100;
		assign  m00_axi_arburst = 1;
		assign  m00_axi_arlock = 0;
		assign  m00_axi_arcache = 0;
		assign  m00_axi_arprot = 0;
		assign  m00_axi_arqos = 0;
        assign  m00_axi_aruser =  1;
        assign data_out_check = (data_out == 128'h1111_1111_1111_1111) ? 1 : 0;
        
        
    //assign wr_addr_global = load_phase ? wr_addr_global_initial : wr_addr_global_ctl ;
    //assign rd_addr_global = load_phase ? rd_addr_global_initial : rd_addr_global_ctl ;
    //assign we_global = load_phase ? we_global_initial : we_global_ctl ;
    //assign we_global_ctl = 0;
   // assign data_in_global = load_phase ? data_load_in_global : store_in_global_RAM;
    delay delay_inst(
        .clk(clk),
        .rst_n(reset_n),
        .IFM_C(OFM_C),
        .OFM_W_layer2(OFM_W_layer2),
        .OFM_C(OFM_C_layer2),
        .done_compute(ready),
        .done_compute_delay(ready_delay)
    );
    
    Global_top_fused_control_unit_axi Global_control_unit(
        .clk(clk),
        .reset_n(reset_n),
        .start(start),
        .ready(ready),
        .IFM_C(IFM_C),
        .IFM_W(IFM_W),

    // Global BRAM signal
        //.wr_addr_global(wr_addr_global_ctl),
//        .rd_addr_global(rd_addr_global_ctl),
//        .we_global(wr_addr_global_ctl),

    // Load BRAM signal
        .wr_addr_fused(wr_addr_fused),
        .rd_addr_fused(rd_addr_fused),
        .we_fused(we_fused),


    //signal for infor of size
        .base_addr_IFM(base_addr_IFM),
        .size_IFM(size_IFM),
        .base_addr_Weight_layer_1(base_addr_Weight_layer_1),
        .size_Weight_layer_1(size_Weight_layer_1),
        .base_addr_Weight_layer_2(base_addr_Weight_layer_2),
        .size_Weight_layer_2(size_Weight_layer_2),
        .size_bias(size_bias),

    // write on Global BRAN
        .valid_layer2(we_global_ctl),
        .col_index_OFM(col_index_OFM),
        .done_compute(done_compute),

        .size_3(size_3), //342
        .size_6(size_6), //1026
        .start_read(start_read),
        .addr_read(addr_read),
        .valid_data(valid_dram),
        .done_add_row(done_add_row),
        .size_change(size_change) //1824
    );
    Config_input_register input_reg(
        .clk(clk),
        .reset_n(reset_n),
        .done_block(done_compute),
        .IFM_C_0(IFM_C),
        .IFM_C_layer2_0(IFM_C_layer2),
        .IFM_W_0(IFM_W),
        .KERNEL_W_0(KERNEL_W),
        .OFM_C_0(OFM_C),
        .OFM_C_layer2_0(OFM_C_layer2),
        .OFM_W_0(OFM_W),
        .OFM_W_layer2_0(OFM_W_layer2),
        .add_signal_0(add_signal),
        .base_addr_IFM_0(base_addr_IFM),
        .addr_4_0(addr_4),
        .base_addr_OFM_0(base_addr_OFM),
        .base_addr_Weight_layer_1_0(base_addr_Weight_layer_1),
        .base_addr_Weight_layer_2_0(base_addr_Weight_layer_2),
        .base_addr_no_padding_0(base_addr_no_padding),
        .num_of_line_for_pipeline_0(num_of_line_for_pipeline),
        .rd_addr_global_initial_0(rd_addr_global_initial),
        .size_2_c_0(size_2_c),
        .size_3_0(size_3),
        .size_6_0(size_6),
        .size_IFM_0(size_IFM),
        .size_Weight_layer_1_0(size_Weight_layer_1),
        .size_Weight_layer_2_0(size_Weight_layer_2),
        .size_change_0(size_change),
        .size_row_0(size_row),
        .start_0(start),
        .stride_0(stride),
        .wr_addr_global_initial_0(wr_addr_global_initial),
        .size_bias(size_bias),
        .block_count(block_count),
        .stem_3x3(stem_3x3),
        .done_fused_area(done_area),
        .enable_block(enable_block),
        .period_c(period_c),
        .addr_period(addr_period),
        .wr_per_en(wr_per_en),
        .final_led(final_led),
        .state_out(state_out),
        .MB_done(MB_done)
    );

    AXI_master master(
    .clk(m00_axi_aclk),
    .reset_n(m00_axi_aresetn),
  	.awvalid(m00_axi_awvalid),
  	.awready(m00_axi_awready),
  	.awaddr(m00_axi_awaddr),
  	.wvalid(m00_axi_wvalid),
  	.wready(m00_axi_wready),
  	.wdata(m00_axi_wdata),
  	.wlast(m00_axi_wlast),
  	.bvalid(m00_axi_bvalid),
  	.bready(m00_axi_bready),
  	.bresp(m00_axi_bresp),
  	.arvalid(m00_axi_arvalid),
  	.arready(m00_axi_arready),
  	.araddr(m00_axi_araddr),
  	.rvalid(m00_axi_rvalid),
  	.rready(m00_axi_rready),
  	.rdata(m00_axi_rdata),
  	.rresp(m00_axi_rresp),
  	.rlast(m00_axi_rlast),
  	.start_write(start_write_total),
  	.start_read(start_read),
  	.addr_read(addr_read),
  	.addr_write(addr_write_out_s),
  	.data_in(data_out_global_s),
  	.valid(valid_dram),
  	.data_out(data_out)
    );
    assign start_write_total = wr_per_en ? 1 : start_write;
    assign addr_write_out_s = wr_per_en ? addr_period : addr_write_out;
    assign data_out_global_s = wr_per_en ? period_c : data_out_global;
    BRAM_General_2_port #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(2039),
        .off_set_shift(4)
    )BRAM_IFM(
    .clk(clk),
    .wr_rd_en(we_fused[20]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr_a(addr_IFM),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .rd_addr_b(addr_read_IFM_add),
    .data_in(data_out),               // Dữ liệu vào
    .data_out_a(IFM_data),               // Dữ liệu ra port_a
    .data_out_b(data_read_IFM_add)               // Dữ liệu ra port_a
    );

    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_0_layer1(
    .clk(clk),
    .wr_rd_en(we_fused[0]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_0)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_1_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[1]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_1)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_2_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[2]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_2)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_3_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[3]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_3)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_4_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[4]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_4)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_5_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[5]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_5)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_6_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[6]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_6)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_7_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[7]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_7)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_8_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[8]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_8)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_9_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[9]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_9)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_10_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[10]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_10)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_11_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[11]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_11)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_12_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[12]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_12)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_13_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[13]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_13)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_14_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[14]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_14)               // Dữ liệu ra
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_15_layer_1(
    .clk(clk),
    .wr_rd_en(we_fused[15]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_15)               // Dữ liệu ra
    );

    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_0_layer_2(
    .clk(clk),
    .wr_rd_en(we_fused[16]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w_n_state),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_0_n_state)               // Dữ liệu ra
    );

    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_1_layer_2(
    .clk(clk),
    .wr_rd_en(we_fused[17]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w_n_state),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_1_n_state)               // Dữ liệu ra
    );

    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_2_layer_2(
    .clk(clk),
    .wr_rd_en(we_fused[18]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w_n_state),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_2_n_state)               // Dữ liệu ra
    );

    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4)
    )BRAM_Weight_3_layer_2(
    .clk(clk),
    .wr_rd_en(we_fused[19]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr(addr_w_n_state),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .data_in(data_out),               // Dữ liệu vào
    .data_out(Weight_3_n_state)               // Dữ liệu ra
    );

    BRAM_Weight_2_port #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(2039),
        .off_set_shift(4)
    )BRAM_bias(
    .clk(clk),
    .wr_rd_en(we_fused[21]),                               // Write enable
    .wr_addr(wr_addr_fused),            // Địa chỉ ghi
    .rd_addr_a(addr_bias),  // Địa chỉ đọc (địa chỉ byte → cần dịch)
    .rd_addr_b(addr_bias_layer_2),
    .data_in(data_out),               // Dữ liệu vào
    .data_out_a(bias_in),               // Dữ liệu ra port_a
    .data_out_b(bias_in_layer_2)               // Dữ liệu ra port_a
    );

    Bias_unit_v1 bias_add(
        .clk(clk),
        .reset_n(reset_n),
        .data_in_1 (OFM_0),
        .data_in_2 (OFM_1),
        .data_in_3 (OFM_2),
        .data_in_4 (OFM_3),
        .data_in_5 (OFM_4),
        .data_in_6 (OFM_5),
        .data_in_7 (OFM_6),
        .data_in_8 (OFM_7),
        .data_in_9 (OFM_8),
        .data_in_10(OFM_9),
        .data_in_11(OFM_10),
        .data_in_12(OFM_11),
        .data_in_13(OFM_12),
        .data_in_14(OFM_13),
        .data_in_15(OFM_14),
        .data_in_16(OFM_15),
        .data_in_layer_2_1 (OFM_0_n_state),
        .data_in_layer_2_2 (OFM_1_n_state),
        .data_in_layer_2_3 (OFM_2_n_state),
        .data_in_layer_2_4 (OFM_3_n_state),
        .valid(valid_6),
        .valid_layer_2(PE_finish_PE_cluster1x1_6),
        .OFM_C(OFM_C),
        .OFM_C_layer_2(OFM_C_layer2),
        .bias_in(bias_in),
        .bias_in_layer_2(bias_in_layer_2),
        .layer_index(block_count*2),
        .done_block(start),
        .addr_bias(addr_bias),
        .addr_bias_layer_2(addr_bias_layer_2),
        .data_out_1 (OFM_bias_0),
        .data_out_2 (OFM_bias_1),
        .data_out_3 (OFM_bias_2),
        .data_out_4 (OFM_bias_3),
        .data_out_5 (OFM_bias_4),
        .data_out_6 (OFM_bias_5),
        .data_out_7 (OFM_bias_6),
        .data_out_8 (OFM_bias_7),
        .data_out_9 (OFM_bias_8),
        .data_out_10(OFM_bias_9),
        .data_out_11(OFM_bias_10),
        .data_out_12(OFM_bias_11),
        .data_out_13(OFM_bias_12),
        .data_out_14(OFM_bias_13),
        .data_out_15(OFM_bias_14),
        .data_out_16(OFM_bias_15),
        .data_out_layer_2_1(OFM_0_n_state_bias),
        .data_out_layer_2_2(OFM_1_n_state_bias),
        .data_out_layer_2_3(OFM_2_n_state_bias),
        .data_out_layer_2_4(OFM_3_n_state_bias)
    );
    assign finish_for_PE_q = finish_for_PE & done_window_one_bit;
    always_ff @(posedge clk or negedge reset_n) begin
        if(~reset_n) begin
            PE_reset_1 <= 0;
            PE_reset_2 <= 0;
            PE_reset_3 <= 0;
            PE_reset_4 <= 0;
            PE_reset_5 <= 0;
            PE_reset_6 <= 0;
            PE_reset_7 <= 0;
            PE_reset_8 <= 0;
            PE_reset_9 <= 0;
            valid_1 <= 0;
            valid_2 <= 0;
            valid_3 <= 0;
            valid_4 <= 0;
            valid_5 <= 0;
            valid_6 <= 0;
            valid_7 <= 0;
            valid_8 <= 0;
            valid_9 <= 0;
            PE_reset_n_state_wire_1 <= 0;
            PE_reset_n_state_wire_2 <= 0;
            PE_reset_n_state_wire_3 <= 0;
            PE_reset_n_state_wire_4 <= 0;
            PE_reset_n_state_wire_5 <= 0;
            PE_reset_n_state_wire_6 <= 0;
            PE_finish_PE_cluster1x1_1 <= 0;
            PE_finish_PE_cluster1x1_2 <= 0;
            PE_finish_PE_cluster1x1_3 <= 0;
            PE_finish_PE_cluster1x1_4 <= 0;
            PE_finish_PE_cluster1x1_5 <= 0;
            PE_finish_PE_cluster1x1_6 <= 0;
            done_window_one_bit_1 <= 0;
            done_window_one_bit_2 <= 0;
            done_window_one_bit_3 <= 0;
            done_window_one_bit_4 <= 0;
            done_window_one_bit_5 <= 0;
            done_window_one_bit_6 <= 0;
            done_window_one_bit_7 <= 0;
            done_window_one_bit_8 <= 0;
            done_window_one_bit_9 <= 0;
        end
        else begin
            PE_reset_1 <= done_window_for_PE_cluster; 
            PE_reset_2 <= PE_reset_1;
            PE_reset_3 <= PE_reset_2;
            PE_reset_4 <= PE_reset_3;
            PE_reset_5 <= PE_reset_4;
            PE_reset_6 <= PE_reset_5;
            PE_reset_7 <= PE_reset_6;
            PE_reset_8 <= PE_reset_7;
            PE_reset_9 <= PE_reset_8;

            valid_1 <= finish_for_PE_q;
            valid_2 <= valid_1;
            valid_3 <= valid_2;
            valid_4 <= valid_3;
            valid_5 <= valid_4;
            valid_6 <= valid_5;
            valid_7 <= valid_6;
            valid_8 <= valid_7;
            valid_9 <= valid_8;

            PE_reset_n_state_wire_1 <= PE_reset_n_state_wire;
            PE_reset_n_state_wire_2 <= PE_reset_n_state_wire_1;
            PE_reset_n_state_wire_3 <= PE_reset_n_state_wire_2;
            PE_reset_n_state_wire_4 <= PE_reset_n_state_wire_3;
            PE_reset_n_state_wire_5 <= PE_reset_n_state_wire_4;
            PE_reset_n_state_wire_6 <= PE_reset_n_state_wire_5;

            PE_finish_PE_cluster1x1_1 <= PE_finish_PE_cluster1x1;
            PE_finish_PE_cluster1x1_2 <= PE_finish_PE_cluster1x1_1;
            PE_finish_PE_cluster1x1_3 <= PE_finish_PE_cluster1x1_2;
            PE_finish_PE_cluster1x1_4 <= PE_finish_PE_cluster1x1_3;
            PE_finish_PE_cluster1x1_5 <= PE_finish_PE_cluster1x1_4;
            PE_finish_PE_cluster1x1_6 <= PE_finish_PE_cluster1x1_5;
            
            done_window_one_bit_1 <= done_window_one_bit;
            done_window_one_bit_2 <= done_window_one_bit_1;
            done_window_one_bit_3 <= done_window_one_bit_2;
            done_window_one_bit_4 <= done_window_one_bit_3;
            done_window_one_bit_5 <= done_window_one_bit_4;
            done_window_one_bit_6 <= done_window_one_bit_5;
            done_window_one_bit_7 <= done_window_one_bit_6;
            done_window_one_bit_8 <= done_window_one_bit_7;
            done_window_one_bit_9 <= done_window_one_bit_8;
        end  
    end
    addr_gen_fused addr_gen(
        .clk(clk),
        .rst_n(reset_n),
        .KERNEL_W(KERNEL_W),
        .OFM_W(OFM_W),
        .OFM_C(OFM_C),
        .IFM_C(IFM_C),
        .IFM_W(IFM_W),
        .stride(stride),
        //.ready(cal_start),
        .ready(ready),
        .addr_in(base_addr),
        .req_addr_out_filter(addr_w),
        .req_addr_out_ifm(addr_IFM),
        .done_compute_all(done_compute),
        .done_window(done_window_one_bit),
        .finish_for_PE(finish_for_PE),
        .addr_valid_filter(addr_valid),
        .col_index_OFM(col_index_OFM),
        .num_of_line_for_pipeline(num_of_line_for_pipeline),
        .state_out(state_out),
        .done_tensor(done_tensor),
        .num_of_tiles_for_PE(tile)
    );
    CONV_1x1_controller_v1 CONV_1x1_controller_inst(
        .clk(clk),
        .reset_n(reset_n),
        .valid(valid_9),
        .weight_c(IFM_C_layer2),
        .num_filter(OFM_C_layer2),
        .cal_start(ready_delay),
        .addr_ifm(addr_ram_next_rd),
        .addr_weight(addr_w_n_state),
        .PE_reset(PE_reset_n_state_wire),
        .done_tensor(done_tensor),
        .PE_finish(PE_finish_PE_cluster1x1)
    );

    //
     Hex_PE_double_DSP_cluster_quad PE_cluster_1x1(
        .clk(clk),
        .reset_n(reset_n),
        .PE_reset(PE_reset_n_state_wire_6),
        .Weight_0_d(Weight_0_n_state),
        .Weight_1_d(Weight_1_n_state),
        .Weight_2_d(Weight_2_n_state),
        .Weight_3_d(Weight_3_n_state),
        .IFM_d(out_BRAM_CONV),
        .OFM_0(OFM_0_n_state),
        .OFM_1(OFM_1_n_state),
        .OFM_2(OFM_2_n_state),
        .OFM_3(OFM_3_n_state)
    );
    
    Hex_PE_double_DSP_cluster PE_cluster_layer1(
        .clk(clk),
        .reset_n(reset_n),
        .PE_reset(PE_reset_6),
        .PE_finish(PE_finish),
        //.valid(valid),
        .IFM_d(IFM_data),
        .Weight_0_d(Weight_0),
        .Weight_1_d(Weight_1),
        .Weight_2_d(Weight_2),
        .Weight_3_d(Weight_3),
        .Weight_4_d(Weight_4),
        .Weight_5_d(Weight_5),
        .Weight_6_d(Weight_6),
        .Weight_7_d(Weight_7),
        .Weight_8_d(Weight_8),
        .Weight_9_d(Weight_9),
        .Weight_10_d(Weight_10),
        .Weight_11_d(Weight_11),
        .Weight_12_d(Weight_12),
        .Weight_13_d(Weight_13),
        .Weight_14_d(Weight_14),
        .Weight_15_d(Weight_15),
        .OFM_0(OFM_0),
        .OFM_1(OFM_1),
        .OFM_2(OFM_2),
        .OFM_3(OFM_3),
        .OFM_4(OFM_4),
        .OFM_5(OFM_5),
        .OFM_6(OFM_6),
        .OFM_7(OFM_7),
        .OFM_8(OFM_8),
        .OFM_9(OFM_9),
        .OFM_10(OFM_10),
        .OFM_11(OFM_11),
        .OFM_12(OFM_12),
        .OFM_13(OFM_13),
        .OFM_14(OFM_14),
        .OFM_15(OFM_15)
    );
    Hswish active0(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_0),
        .OFM_active(OFM_active_0)
    );
    Hswish active1(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_1),
        .OFM_active(OFM_active_1)
    );
    Hswish active2(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_2),
        .OFM_active(OFM_active_2)
    );
    Hswish active3(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_3),
        .OFM_active(OFM_active_3)
    );
    Hswish active4(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_4),
        .OFM_active(OFM_active_4)
    );
    Hswish active5(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_5),
        .OFM_active(OFM_active_5)
    );
    Hswish active6(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_6),
        .OFM_active(OFM_active_6)
    );
    Hswish active7(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_7),
        .OFM_active(OFM_active_7)
    );
    Hswish active8(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_8),
        .OFM_active(OFM_active_8)
    );
    Hswish active9(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_9),
        .OFM_active(OFM_active_9)
    );
    Hswish active10(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_10),
        .OFM_active(OFM_active_10)
    );
    Hswish active11(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_11),
        .OFM_active(OFM_active_11)
    );
    Hswish active12(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_12),
        .OFM_active(OFM_active_12)
    );
    Hswish active13(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_13),
        .OFM_active(OFM_active_13)
    );
    Hswish active14(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_14),
        .OFM_active(OFM_active_14)
    );
    Hswish active15(
        .clk(clk),
        .reset_n(reset_n),
        .OFM(OFM_bias_15),
        .OFM_active(OFM_active_15)
    );
    
    assign done_window_for_PE_cluster       =   {16{done_window_one_bit}};
    assign finish_for_PE_cluster            =   1 && ( addr_IFM != 'b0 )   ? {16{valid_9}} : 16'b0;
    assign valid                            =   finish_for_PE_cluster;

    assign data_write_pipeline_bram = {OFM_active_15,OFM_active_14,OFM_active_13,OFM_active_12,OFM_active_11,OFM_active_10,OFM_active_9,OFM_active_8,OFM_active_7,OFM_active_6,OFM_active_5,OFM_active_4,OFM_active_3,OFM_active_2,OFM_active_1,OFM_active_0};


    wire [1:0]  control_mux_wire;
    wire [31:0] addr_ram_next_wr_wire;
    wire        wr_en_next_write;
    Write_for_Bram_controller data_write_controller(
        .clk(clk),
        .reset_n(reset_n),
        .OFM_C(IFM_C_layer2),
        .valid(valid_9),
        .write_addr(addr_ram_next_wr_wire)
    );
    BRAM_General #(
        .DATA_WIDTH_IN(128),
        .DATA_WIDTH_OUT(128),
        .DEPTH(360),
        .off_set_shift(4) 
        )BRAM_IFM_layer2(
        .clk(clk),
        .rd_addr(addr_ram_next_rd),
        .wr_addr(addr_ram_next_wr_wire),
        .wr_rd_en(done_window_one_bit_9),
        .data_in(data_write_pipeline_bram),
        .data_out(out_BRAM_CONV)
    );
    Register_for_fused reg_for_write_in_global(
        .clk(clk),
        .reset_n(reset_n),
        .data_in({OFM_3_n_state_bias[7:0],OFM_2_n_state_bias[7:0],OFM_1_n_state_bias[7:0],OFM_0_n_state_bias[7:0]}),
        .valid(PE_finish_PE_cluster1x1_6),
        .data_out(data_out_reg_fused),
        .valid_out(we_out_reg_fused)
    );
    control_padding_fused control_padding_for_write(
        .clk(clk),
        .rst_n(reset_n),
        .valid(axi_write),
        .start(ready),
        .data_in(axi_data_in),
        .OFM_C(OFM_C_layer2),
        .OFM_W(OFM_W_layer2),
        .padding(1),
        .wr_en(valid_addr),
        .base_addr(base_addr_OFM),
        .addr_next(wr_addr_global_ctl),
        .data_out(store_in_global_RAM)
    //.valid_for_next_pipeline()
    );

    assign axi_write = stem_3x3 ? valid_9 :  we_out_reg_fused;

    assign axi_data_in = stem_3x3 ?  data_write_pipeline_bram : data_out_reg_fused;
    Add_layer add_short_cut(
        .clk(clk),
        .reset_n(reset_n),
        .valid(valid_addr),
        .data_out_k(store_in_global_RAM),
        .addr_write(wr_addr_global_ctl),
        .data_read(data_read_IFM_add),
        .add_signal(add_signal),
        .addr_4(addr_4),
        .base_addr(base_addr_no_padding),
        .size_row(size_row),
        .size_2_c(size_2_c),

        .start_write(start_write),
        .addr_write_out(addr_write_out),
        .addr_read(addr_read_IFM_add),
        .data_out(data_out_global),
        .done_add_row(done_add_row)
    );
endmodule