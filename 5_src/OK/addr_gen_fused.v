module  addr_gen_fused #(
    // Các tham số cấu hình cho module
    parameter TOTAL_PE   = 16,          // Tổng số phần tử xử lý (Processing Elements)
    parameter DATA_WIDTH = 32,          // Độ rộng dữ liệu
    parameter total_PE_shift =4,        // log2(TOTAL_PE), dùng cho phép dịch bit
    parameter num_of_mul_in_PE =16      // Số lượng bộ nhân trong mỗi PE
)(
    input  wire clk,
    input  wire rst_n,                  // Reset tích cực mức thấp
    input  wire [3:0] KERNEL_W,         // Kích thước kernel (ví dụ: 3 cho 3x3)
    input  wire [15:0] OFM_W,           // Chiều rộng của Output Feature Map
    input  wire [15:0] OFM_C,           // Số kênh của Output Feature Map
    input  wire [15:0] IFM_C,           // Số kênh của Input Feature Map
    input  wire [15:0] IFM_W,           // Chiều rộng của Input Feature Map
    input  wire [1:0] stride,           // Bước trượt (stride)
    input  wire ready,                  // Tín hiệu báo sẵn sàng từ bên ngoài
    input  wire [31:0] addr_in,         // Địa chỉ cơ sở đầu vào
    input wire [6:0] num_of_line_for_pipeline, // Số dòng đệm cho pipeline
    input wire [2:0] state_out,         // Trạng thái từ module ngoài (điều khiển luồng)
    input wire done_tensor,             // Tín hiệu báo đã xong tensor
    
    output wire [31:0] req_addr_out_ifm,    // Địa chỉ yêu cầu cho IFM
    output wire [31:0] req_addr_out_filter, // Địa chỉ yêu cầu cho bộ lọc (weights)
    output reg  [31:0] coef_for_multiply_addr, // Địa chỉ hệ số nhân
    output reg done_compute,            // Cờ báo hoàn thành tính toán một phần
    output reg done_compute_all,        // Cờ báo hoàn thành toàn bộ
    output reg finish_for_PE,           // Cờ báo PE đã xong việc
    output reg addr_valid_ifm,          // Tín hiệu báo địa chỉ IFM hợp lệ
    output reg done_window,             // Cờ báo đã xử lý xong một cửa sổ trượt
    output wire addr_valid_filter,      // Tín hiệu báo địa chỉ Filter hợp lệ
    output wire [7:0] num_of_tiles_for_PE, // Số lượng tile cần cho PE
    output reg [15:0] col_index_OFM     // Chỉ số cột hiện tại của OFM
);

wire in_progress;
reg [15:0] count_for_a_Window;          // Đếm số điểm trong một cửa sổ kernel
reg [15:0] count_for_multiply;
reg [15:0] count_for_a_OFM;             // Đếm số điểm OFM đã tính
reg [15:0] count_for_a_OFM_in_a_pipeline_tile; // Đếm OFM trong một tile pipeline
reg [15:0] row_index_KERNEL;            // Chỉ số hàng trong kernel đang quét
reg [15:0] col_index_KERNEL;            // Chỉ số cột trong kernel đang quét

reg[2:0] count_for_waiting_mux_data;    // Bộ đếm chờ dữ liệu mux

reg [15:0] row_index_OFM;               // Chỉ số hàng hiện tại của OFM
reg [15:0] tiles_count;                 // Đếm số lượng tile (phân chia theo chiều sâu kênh)
reg [31:0] addr_fetch_ifm;              // Thanh ghi chứa địa chỉ IFM hiện tại
// Các thanh ghi dự đoán địa chỉ tiếp theo để tối ưu tốc độ
reg [31:0] predict_line_addr_fetch_ifm; 
reg [31:0] predict_window_addr_fetch_ifm;
reg [31:0] predict_window_OFM_addr_fetch_ifm;
reg [31:0] addr_fetch_filter;           // Thanh ghi chứa địa chỉ Filter hiện tại
reg [31:0] window_start_addr_ifm;       // Địa chỉ bắt đầu của cửa sổ IFM hiện tại
reg [31:0] window_start_addr_filter;    // Địa chỉ bắt đầu của cửa sổ Filter hiện tại


// Mã hóa trạng thái FSM cho việc sinh địa chỉ IFM
parameter START_ADDR_IFM        = 2'b00; // Trạng thái khởi tạo/chờ
parameter FETCH_WINDOW          = 2'b01; // Trạng thái quét các điểm trong cửa sổ kernel
parameter NEXT_WINDOW           = 2'b10; // Trạng thái chuyển sang cửa sổ trượt tiếp theo
parameter PENDING               = 2'b11; // Trạng thái chờ
reg [2:0] current_state_IFM, next_state_IFM;


// Mã hóa trạng thái FSM cho việc sinh địa chỉ Trọng số (Weight/Filter)
parameter START_ADDR_FILTER     = 1'b0;
parameter FETCH_FILTER          = 1'b1;
reg current_state_FILTER, next_state_FILTER;

// Mã hóa trạng thái FSM cho hệ số nhân (có thể là bias hoặc scale)
parameter START_ADDR_MULTIPLY     = 1'b0;
parameter FETCH__MULTIPLY          = 1'b1;
reg current_state_MULTIPLY, next_state_MULTIPLY;

// Tính toán dịch bit cho stride (stride=1 -> 0, stride=2 -> 1)
wire [2:0] stride_shift;
assign stride_shift = (stride == 1 ) ? 0 : (stride == 2 ? 1 : 0);

//reg [7:0] num_of_mul_in_PE = 4; 
//---------------------------------------------------LUT-num_of_mul_in_PE--------------------------------------------------------//
// Tính toán số bit dịch dựa trên số lượng bộ nhân (hardcoded là 4 ở đây, logic comment bên dưới bị bỏ qua)
wire [7:0] num_of_mul_in_PE_shift=4; 

// always @(*) begin
//     case (num_of_mul_in_PE)
//         'h2 : begin
//             num_of_mul_in_PE_shift = 'h1;
//         end
//         'h4: begin
//             num_of_mul_in_PE_shift = 'h2;
//         end
//         'h8: begin
//             num_of_mul_in_PE_shift = 'h3;
//         end
//         'h10: begin
//             num_of_mul_in_PE_shift = 'h4;
//         end
//         default : 
//             num_of_mul_in_PE_shift = 'h2;
//     endcase 
// end

//---------------------------------------------------LUT-KERNEL_W--------------------------------------------------------//
// Bảng tra (LUT) để tính tổng số điểm trong kernel (KERNEL_W^2)
reg [7:0] num_of_KERNEL_points; // = KERNEL_W *KERNEL_W

always @(*) begin
    case (KERNEL_W)
        'h3 : begin
            num_of_KERNEL_points = 'h9; // 3x3 = 9
        end
        'h2: begin
            num_of_KERNEL_points = 'h4; // 2x2 = 4
        end
        'h1: begin
            num_of_KERNEL_points = 'h1; // 1x1 = 1
        end
        default : 
            num_of_KERNEL_points = 'h9;
    endcase
end

//---------------------------------------------------LUT-KERNEL_W--------------------------------------------------------//
// Tương tự như trên, tính số điểm OFM (có vẻ dư thừa hoặc dùng cho mục đích khác giống kernel)
reg [7:0] num_of_OFM_points; // = KERNEL_W *KERNEL_W

always @(*) begin
    case (KERNEL_W)
        'h3 : begin
            num_of_OFM_points = 'h9;
        end
        'h2: begin
            num_of_OFM_points = 'h4;
        end
        default : 
            num_of_OFM_points = 'h9;
    endcase
end

// Tính số lượng tile dựa trên số kênh đầu vào và số bộ nhân
wire [7:0] num_of_tiles         = IFM_C >> num_of_mul_in_PE_shift ;

assign num_of_tiles_for_PE  = OFM_C >> total_PE_shift;
//---------------------------------------------------LUT-num_of_tiles_shift--------------------------------------------------------//
// Tính số bit dịch tương ứng với số lượng tile (log2(num_of_tiles))
reg [7:0] num_of_tiles_shift; // use shift operation
always @(*) begin
    case (num_of_tiles)
        'd2 : begin
            num_of_tiles_shift = 'h1;
        end
        'd4: begin
            num_of_tiles_shift = 'h2;
        end
        'd8: begin
            num_of_tiles_shift = 'h3;
        end
        'd16: begin
            num_of_tiles_shift = 'h4;
        end
        default : 
            num_of_tiles_shift = 'h2;
    endcase
end
//---------------------------------------------------LUT-IFM_C_shift--------------------------------------------------------//
// Tính số bit dịch cho số kênh đầu vào (log2(IFM_C))
reg [7:0] IFM_C_shift; // use shift operation
always @(*) begin
    case (IFM_C)
        'd2 : begin
            IFM_C_shift = 'h1;
        end
        'd4: begin
            IFM_C_shift = 'h2;
        end
        'd8: begin
            IFM_C_shift = 'h3;
        end
        'd16: begin
            IFM_C_shift = 'h4;
        end
        'd32: begin
            IFM_C_shift = 'h5;
        end
        default : 
            IFM_C_shift = 'h2;
    endcase
end
//---------------------------------------------------LUT-OFM_C_shift--------------------------------------------------------//
// Tính số bit dịch cho số kênh đầu ra (log2(OFM_C))
reg [7:0] OFM_C_shift; // use shift operation
always @(*) begin
    case (OFM_C)
        'd2 : begin
            OFM_C_shift = 'h1;
        end
        'd4: begin
            OFM_C_shift = 'h2;
        end
        'd8: begin
            OFM_C_shift = 'h3;
        end
        'd16: begin
            OFM_C_shift = 'h4;
        end
        'd32: begin
            OFM_C_shift = 'h5;
        end
        'd64: begin
            OFM_C_shift = 'h6;
        end
        'd128: begin
            OFM_C_shift = 'h7;
        end
        default : 
            OFM_C_shift = 'h2;
    endcase
end
    // Các định nghĩa trạng thái cho khối điều khiển bên ngoài (state_out)
    parameter STEM         = 3'b001;
    parameter BLOCK_2A     = 3'b011;
    parameter BLOCK_2B     = 3'b100;
    parameter BLOCK_3A     = 3'b101;
    parameter BLOCK_3B     = 3'b110;


//---------------------------------------------------IFM---------------------------------------------------------//
// Thanh ghi trạng thái FSM cho IFM
always @(posedge clk or negedge rst_n) begin
    if (!rst_n)
        current_state_IFM <= START_ADDR_IFM;
    else
        current_state_IFM <= next_state_IFM;
end

/////////////////////// FSM Next State Logic ///////////////////////
// Logic chuyển trạng thái kế tiếp cho IFM
always @(*) begin
    addr_valid_ifm  = 1'b0;
    case (current_state_IFM)
        START_ADDR_IFM: begin
            // Nếu sẵn sàng và chưa tính xong hết OFM -> Bắt đầu lấy dữ liệu cửa sổ
            if ( ready && (count_for_a_OFM < OFM_W*OFM_W -1 )  ) begin
                next_state_IFM =    FETCH_WINDOW ;
            end else begin
                next_state_IFM =    START_ADDR_IFM;
                
            end
            addr_valid_ifm  = 1'b0;
        end

        FETCH_WINDOW: begin
            // Quét qua các điểm trong cửa sổ kernel và các tile kênh
            if ( count_for_a_Window < num_of_KERNEL_points * num_of_tiles * num_of_tiles_for_PE  -1) begin
            //if ( count_for_a_Window <  (num_of_KERNEL_points << (IFM_C_shift - num_of_mul_in_PE_shift + OFM_C_shift - total_PE_shift) ) -1 ) begin
                next_state_IFM =    FETCH_WINDOW ;
                addr_valid_ifm  = 1'b1; // Địa chỉ hợp lệ để đọc
            end else begin
                // Khi đã quét xong một cửa sổ
                if (row_index_OFM == OFM_W-1) begin
                    // Kiểm tra điều kiện biên để chuyển sang cửa sổ tiếp theo hoặc chờ
                    if((row_index_OFM ==0 && col_index_OFM==0)) begin
                        next_state_IFM =    NEXT_WINDOW;
                        addr_valid_ifm  =   1;
                    end else begin
                        next_state_IFM  =   PENDING ;
                        addr_valid_ifm  =   0;
                    end
                end else begin
                    //next_state_IFM =    NEXT_WINDOW;
                    if((row_index_OFM ==0 && col_index_OFM==0)) begin
                        next_state_IFM =    NEXT_WINDOW;
                        addr_valid_ifm  =   1;
                    end else begin
                        next_state_IFM  =   PENDING ;
                        addr_valid_ifm  =   0;
                    end
                end
            end
            
            // if ( count_for_a_OFM == OFM_W*OFM_W ) done_compute    =  1;
            // else done_compute    =  0;
        end
        PENDING : begin
            // Trạng thái chờ, kiểm tra tín hiệu done_tensor hoặc trạng thái khối để tiếp tục
            if( done_tensor || ( (state_out == BLOCK_2B ) || (state_out == BLOCK_3B ) || (state_out == STEM ) ) ) begin
                next_state_IFM  =   NEXT_WINDOW ;
                addr_valid_ifm  =   0;
            end else begin
                addr_valid_ifm  =   0;
                
                next_state_IFM  =   PENDING ;
                // if ((col_index_OFM <= OFM_W-3 )) begin
                //     next_state_IFM  =   PENDING ;
                //     addr_valid_ifm  =   0;
                // end else begin
                //     if (col_index_OFM != OFM_W ) next_state_IFM  = NEXT_WINDOW ;
                //     else next_state_IFM  =   PENDING ;
                    
                // end
                
            end

        end

        NEXT_WINDOW: begin
            // Chuyển sang cửa sổ tiếp theo trong pipeline
            if (count_for_a_OFM_in_a_pipeline_tile < OFM_W*num_of_line_for_pipeline -1 )   begin
                next_state_IFM  =   FETCH_WINDOW ;
                
            end else begin
                next_state_IFM  =    START_ADDR_IFM;
                
            end
            addr_valid_ifm  = 1'b1;
        end

        default: begin
            next_state_IFM  = START_ADDR_IFM;
            addr_valid_ifm  = 1'b0;
        end

    endcase
end
/////////////////////// stride logic  ///////////////////////
// Logic tính toán offset địa chỉ dựa trên stride (bước trượt)
reg [31:0] stride_offset_for_col;
always @(*) begin  
    case ( stride )
    'h1: stride_offset_for_col  =   0;
    'h2: // stride_offset_for_col  =   ( IFM_W << (stride_shift-1) << IFM_C_shift );
            // Nếu stride = 2, tính offset nhảy cóc qua cột
            stride_offset_for_col  =   ( (IFM_W << (stride_shift-1)) * IFM_C );
    default: begin
        stride_offset_for_col  =   0;
    end
    endcase
    
end

// Logic bỏ qua pixel (skip) khi kích thước lẻ hoặc do stride
reg [7:0] skip_a_pixel;
always @(*) begin  
    case ( IFM_W[0] )
    
    'b0: begin 
        if (stride ==2) skip_a_pixel    =   IFM_C;
        else            skip_a_pixel    =   'h0;
    end
    'b1: begin 
                        skip_a_pixel    =   'h0;
    end
    endcase
end
                
/////////////////////// FSM Output Logic ///////////////////////
// Logic tính toán trước các địa chỉ (Predict Address) để chuẩn bị cho chu kỳ sau
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        predict_line_addr_fetch_ifm         <= 'h0;
        predict_window_addr_fetch_ifm       <= 'h0;
        predict_window_OFM_addr_fetch_ifm   <= 'h0;
        done_window                         <= 'h0;
        finish_for_PE                       <= 'h0;

    end
    else begin

        // Dự đoán địa chỉ dòng tiếp theo khi đang ở gần cuối hàng kernel
        //if ( (row_index_KERNEL == (KERNEL_W  << num_of_tiles_shift) -4 )  ) begin 
        if ( (row_index_KERNEL == (KERNEL_W  *num_of_tiles) -2 )  ) begin 
            if ( col_index_KERNEL != (KERNEL_W -1))
            //predict_line_addr_fetch_ifm         <= predict_line_addr_fetch_ifm + (IFM_W << IFM_C_shift ) ;
            predict_line_addr_fetch_ifm         <= predict_line_addr_fetch_ifm + (IFM_W *IFM_C ) ;
            else 
            predict_line_addr_fetch_ifm         <= window_start_addr_ifm  ;
        end

        // Dự đoán địa chỉ cửa sổ tiếp theo (trượt ngang)
        //if ( (row_index_KERNEL == (KERNEL_W  << num_of_tiles_shift) -3 ) && ( col_index_KERNEL == KERNEL_W -1  )  && ( tiles_count == num_of_tiles_for_PE -1  ) ) begin 
        if ( (row_index_KERNEL == (KERNEL_W  * num_of_tiles) -2 ) && ( col_index_KERNEL == KERNEL_W -1  )  && ( tiles_count == num_of_tiles_for_PE -1  ) ) begin 
            predict_window_addr_fetch_ifm       <= window_start_addr_ifm + ( IFM_C << stride_shift );
            predict_line_addr_fetch_ifm         <= window_start_addr_ifm + ( IFM_C << stride_shift );
        end
        
        // Dự đoán địa chỉ cửa sổ OFM tiếp theo (trượt dọc/xuống dòng)
        //if ( (row_index_KERNEL == (KERNEL_W << num_of_tiles_shift) -2 ) && ( col_index_KERNEL == KERNEL_W -1  ) && ( tiles_count == num_of_tiles_for_PE -1  ) && ( row_index_OFM == OFM_W -1 ) ) begin
        if ( (row_index_KERNEL == (KERNEL_W * num_of_tiles) -2 ) && ( col_index_KERNEL == KERNEL_W -1  ) && ( tiles_count == num_of_tiles_for_PE -1  ) && ( row_index_OFM == OFM_W -1 ) ) begin 
            // ...existing code...
            predict_window_OFM_addr_fetch_ifm   <= window_start_addr_ifm + ( KERNEL_W *IFM_C ) + stride_offset_for_col + skip_a_pixel;
            predict_window_addr_fetch_ifm       <= window_start_addr_ifm + ( KERNEL_W *IFM_C ) + stride_offset_for_col + skip_a_pixel;
            predict_line_addr_fetch_ifm         <= window_start_addr_ifm + ( KERNEL_W *IFM_C ) + stride_offset_for_col + skip_a_pixel;
        end
        if (done_compute) begin 
            predict_line_addr_fetch_ifm         <= 0  ;  
            predict_window_addr_fetch_ifm       <= 0 ;
            predict_window_OFM_addr_fetch_ifm   <= 0 ;

        end
        // ...existing code...

        // Logic xác định khi nào xong một cửa sổ (done_window) và xong cho PE (finish_for_PE)
        if ( ( row_index_KERNEL == 'h0 )&& ( col_index_KERNEL ==  'h0 )  ) begin 
            if ( current_state_IFM != PENDING) begin
               if ( current_state_IFM != START_ADDR_IFM) begin
                done_window <= 'b1;
               end
               else begin
                if (count_for_waiting_mux_data <3 ) done_window <= 'b0;
                else done_window <= 'b1;
               end
            end
            if (count_for_a_OFM_in_a_pipeline_tile =='h0 && count_for_a_Window=='h0 && tiles_count=='h0 && addr_fetch_ifm =='h0)
                finish_for_PE <='h0;
            else begin
                finish_for_PE<= 'b1;
            end
        end else begin
            done_window <= 'b0;
            finish_for_PE<= 'b0; 
        end

    end
end

// FSM Output Logic: Cập nhật các bộ đếm và địa chỉ thực tế
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        addr_fetch_ifm          <= 0;
        count_for_a_Window      <= 1'b0;
        count_for_waiting_mux_data <= 0;
        row_index_KERNEL        <= 8'b0;
        count_for_a_OFM         <= 8'b0;
        count_for_a_OFM_in_a_pipeline_tile <=0;
        col_index_KERNEL        <= 8'b0;
        row_index_OFM           <= 8'b0;
        col_index_OFM           <= 8'b0;
        tiles_count             <= 8'b0;
        done_compute            <= 1'h0;
        done_compute_all        <= 0;
        window_start_addr_ifm   <= 8'h0;
    end else begin
        case (current_state_IFM)
            START_ADDR_IFM: begin
                // Khởi tạo các bộ đếm khi bắt đầu
                if ( count_for_a_OFM_in_a_pipeline_tile == 0) begin 
                    if ( count_for_waiting_mux_data <4 ) count_for_waiting_mux_data <= count_for_waiting_mux_data+1;
                end else begin
                    count_for_waiting_mux_data <= 0;
                end

                done_compute    <=  0;
                count_for_a_OFM_in_a_pipeline_tile <=0;
                addr_fetch_ifm          <= addr_in; // Lấy địa chỉ cơ sở
                row_index_KERNEL        <= 8'b0;
                col_index_KERNEL        <= 8'b0;
                col_index_OFM           <= 8'b0;
                count_for_a_Window      <= 8'b0;
                window_start_addr_ifm   <= 8'h0;
                row_index_OFM           <= 8'b0;
                done_compute            <= 1'h0;

                if (count_for_a_OFM < OFM_W*OFM_W -1 ) begin
                end else begin
                    count_for_a_OFM         <= 8'b0;
                    done_compute_all        <=0;

                end
                
            end

            FETCH_WINDOW: begin
                // Logic đếm chờ mux
                if ( count_for_a_OFM_in_a_pipeline_tile == 0) begin 
                    if ( count_for_waiting_mux_data <4 ) count_for_waiting_mux_data <= count_for_waiting_mux_data+1;
                end else begin
                    count_for_waiting_mux_data <= 0;
                end

                count_for_a_Window  <= count_for_a_Window + 'b1;
                
                // Nếu chưa quét hết cửa sổ
                if ( count_for_a_Window < num_of_KERNEL_points* num_of_tiles * num_of_tiles_for_PE  -1) begin
                //if ( count_for_a_Window < (num_of_KERNEL_points <<  (IFM_C_shift - num_of_mul_in_PE_shift + OFM_C_shift - total_PE_shift))   -1) begin
                    //if (row_index_KERNEL    <   KERNEL_W * num_of_tiles -1 ) begin  
                    //if (row_index_KERNEL    <   (KERNEL_W << num_of_tiles_shift) -1 ) begin  
                    
                    // Quét theo chiều sâu (channel tiles) trước
                    if (row_index_KERNEL    <   (KERNEL_W * num_of_tiles) -1 ) begin 
                        row_index_KERNEL    <= row_index_KERNEL + 1'b1;
                        addr_fetch_ifm      <= addr_fetch_ifm + num_of_mul_in_PE; // Tăng địa chỉ theo số lượng bộ nhân              
                    end  
                    else
                    begin
                        // Hết chiều sâu, chuyển sang cột tiếp theo của kernel
                        //if (row_index_KERNEL == (KERNEL_W << num_of_tiles_shift) -1) begin
                        if (row_index_KERNEL == (KERNEL_W * num_of_tiles) -1) begin
                        row_index_KERNEL    <= 'b0;
                        addr_fetch_ifm      <= predict_line_addr_fetch_ifm; // Nhảy đến dòng tiếp theo hoặc vị trí dự đoán
                        end
                        if (col_index_KERNEL    <   KERNEL_W -1 ) begin
                            col_index_KERNEL    <= col_index_KERNEL + 1'b1;
                        end
                        else
                        begin
                            // Hết một mặt kernel, chuyển sang tile PE tiếp theo (nếu có)
                            col_index_KERNEL    <= 'b0;
                            if ( tiles_count    <   num_of_tiles_for_PE)  begin  
                                tiles_count     <=  tiles_count +1'b1 ;
                                
                            end
                        end
                    
                    end
                end else begin
                    // Đã quét xong cửa sổ, chuẩn bị cho cửa sổ tiếp theo
                    addr_fetch_ifm          <=   predict_window_addr_fetch_ifm ;
                    count_for_a_Window      <= 'b0;
                    row_index_KERNEL        <= 'b0;
                    col_index_KERNEL        <= 'b0;
                end
            end 
            PENDING : begin
               
            end

            NEXT_WINDOW: begin
                // Cập nhật các bộ đếm khi chuyển cửa sổ
                count_for_a_OFM             <= count_for_a_OFM + 'b1;
                count_for_a_OFM_in_a_pipeline_tile <= count_for_a_OFM_in_a_pipeline_tile+1;
                tiles_count                 <= 0;
                window_start_addr_ifm       <= predict_window_addr_fetch_ifm;

                if (row_index_KERNEL == 0)      row_index_KERNEL    <= row_index_KERNEL +1;
                if (count_for_a_Window == 0)    count_for_a_Window  <= count_for_a_Window +1;    

                // Kiểm tra xem đã hết dòng pipeline chưa
                if (count_for_a_OFM_in_a_pipeline_tile    <   OFM_W*num_of_line_for_pipeline-1) begin
                    if ( row_index_OFM < OFM_W-1) begin
                        addr_fetch_ifm          <= addr_fetch_ifm + num_of_mul_in_PE ;
                        row_index_OFM           <= row_index_OFM +1;
                    end
                    else
                    begin
                        // Xuống dòng OFM
                        addr_fetch_ifm          <= addr_fetch_ifm +num_of_mul_in_PE ;
                        col_index_OFM           <= col_index_OFM + 1'b1;   
                        row_index_OFM           <=  0;
                        if ( col_index_OFM < OFM_W) begin
                            
                        end
                        else 
                        begin
                            
                        end
                    end

                end else begin    
                     if ( count_for_a_OFM_in_a_pipeline_tile >= OFM_W*num_of_line_for_pipeline-1 ) done_compute    <=  1;
                        else done_compute    <=  0;
                end
                if (count_for_a_OFM >= OFM_W*OFM_W -1 )   begin
                    done_compute_all <=1;
                end else begin
        
                end
                
            end

            default: begin
                addr_fetch_ifm          <= addr_in ;
            end
        endcase
    end
end




assign req_addr_out_ifm = addr_fetch_ifm;


//---------------------------------------------------WEIGHT---------------------------------------------------------//
// FSM State Register cho Weight/Filter
always @(posedge clk or negedge rst_n) begin
    if (!rst_n)
        current_state_FILTER <= START_ADDR_FILTER;
    else
        current_state_FILTER <= next_state_FILTER;
end


// FSM Next State Logic cho Weight
always @(*) begin
    case (current_state_FILTER)
        START_ADDR_FILTER: begin
              if((row_index_OFM ==0 && col_index_OFM==0)) begin
            
                next_state_FILTER   =  FETCH_FILTER ;
                
            end else begin
               if ( done_tensor || ( (state_out == BLOCK_2B ) || (state_out == BLOCK_3B ) ) )begin
                next_state_FILTER   = FETCH_FILTER;
               end else next_state_FILTER   = START_ADDR_FILTER;
            end

        end
        FETCH_FILTER: begin
         
            // Quét địa chỉ trọng số đồng bộ với quá trình quét cửa sổ IFM
            if (count_for_a_Window <  num_of_KERNEL_points * num_of_tiles * num_of_tiles_for_PE  -1) begin
            //if ( count_for_a_Window < (num_of_KERNEL_points <<  (IFM_C_shift - num_of_mul_in_PE_shift + OFM_C_shift - total_PE_shift))   -1) begin
                if (ready) begin
                    next_state_FILTER   = FETCH_FILTER;
                end else begin
                    next_state_FILTER   = START_ADDR_FILTER;
                end
            end else begin
                next_state_FILTER   = START_ADDR_FILTER;
            end
        end
        default: 
                next_state_FILTER   = START_ADDR_FILTER;
    endcase
end


// FSM Output Logic cho Weight
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        addr_fetch_filter   <= 0;
    end else begin
        case (current_state_FILTER)
            START_ADDR_FILTER: begin
                if ( ready ) begin
                    window_start_addr_filter    <=  addr_fetch_filter;
                    if ( addr_valid_ifm ==1 ) begin
                        if (next_state_IFM == START_ADDR_IFM) begin
                            addr_fetch_filter <= addr_in;
                        end else begin
                         addr_fetch_filter    <=addr_fetch_filter + num_of_mul_in_PE; 
                        end
                    end
                end 
                else begin
                    addr_fetch_filter <= addr_in;
                end
            end

            FETCH_FILTER: begin
                if ( next_state_FILTER ==  START_ADDR_FILTER)  addr_fetch_filter    <=  addr_in ;//addr_fetch_filter + num_of_mul_in_PE; 
                if ( addr_valid_ifm ==1 ) begin
                    // Nếu đã quét hết cửa sổ, reset về địa chỉ gốc (trọng số dùng chung cho các cửa sổ trượt)
                    if (count_for_a_Window ==  (num_of_KERNEL_points * num_of_tiles * num_of_tiles_for_PE  -1)) begin
                    //if ( count_for_a_Window == (num_of_KERNEL_points <<  (IFM_C_shift - num_of_mul_in_PE_shift + OFM_C_shift - total_PE_shift)) -1 ) begin
                    addr_fetch_filter           <=  addr_in;
                    end else
                    addr_fetch_filter           <= addr_fetch_filter + num_of_mul_in_PE;  
                end                 
            end
            default: begin
                addr_fetch_filter  <= 'b0;
                
            end
        endcase
    end
end



//---------------------------------------------------MULTIPLY---------------------------------------------------------//
// FSM State Register cho Multiply (Hệ số nhân)
always @(posedge clk or negedge rst_n) begin
    if (!rst_n)
        current_state_MULTIPLY <= START_ADDR_MULTIPLY;
    else
        current_state_MULTIPLY <= next_state_MULTIPLY;
end


// FSM Next State Logic cho Multiply
always @(*) begin
    case (current_state_MULTIPLY)
        START_ADDR_MULTIPLY: begin

            if ( ready ) begin
                next_state_MULTIPLY   =  FETCH__MULTIPLY ;
                
            end else begin
                next_state_MULTIPLY   = START_ADDR_MULTIPLY;
            end

        end
        FETCH__MULTIPLY: begin
         
            if (row_index_KERNEL ==  (num_of_KERNEL_points * num_of_tiles   -1)) begin
            //if ( count_for_a_Window < (num_of_KERNEL_points <<  (IFM_C_shift - num_of_mul_in_PE_shift + OFM_C_shift - total_PE_shift))   -1) begin
                if (ready) begin
                    next_state_MULTIPLY   = FETCH__MULTIPLY;
                end else begin
                    next_state_MULTIPLY   = START_ADDR_MULTIPLY;
                end
            end else begin
                next_state_MULTIPLY   = START_ADDR_MULTIPLY;
            end
        end
        default: 
                next_state_MULTIPLY   = START_ADDR_MULTIPLY;
    endcase
end


// FSM Output Logic cho Multiply
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        coef_for_multiply_addr   <= 0;
    end else begin
        case (current_state_FILTER)
            START_ADDR_FILTER: begin
                if ( ready ) begin
                    if ( addr_valid_ifm ==1 )  coef_for_multiply_addr    <=  coef_for_multiply_addr ;//+ num_of_mul_in_PE; 
                end 
                else begin
                    coef_for_multiply_addr <= 'h0;
                end
            end

            FETCH_FILTER: begin
                if ( addr_valid_ifm ==1 ) begin
                    if (row_index_KERNEL ==  (num_of_KERNEL_points * num_of_tiles   -1)) begin
                    //if ( count_for_a_Window == (num_of_KERNEL_points <<  (IFM_C_shift - num_of_mul_in_PE_shift + OFM_C_shift - total_PE_shift)) -1 ) begin
                    coef_for_multiply_addr           <=  addr_in;
                    end else
                    coef_for_multiply_addr           <= coef_for_multiply_addr + num_of_mul_in_PE;  
                end                 
            end
            default: begin
                coef_for_multiply_addr  <= 'b0;
                
            end
        endcase
    end
end

assign addr_valid_filter   = addr_valid_ifm;
assign req_addr_out_filter = addr_fetch_filter;


endmodule