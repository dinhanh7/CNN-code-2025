module ReLU6(
    input clk,
    input reset_n,
    input signed [15:0] OFM,
    output logic [15:0] OFM_active
);


    // assign tmp = OFM[15] ? 0 : OFM;
    // assign OFM_tmp = OFM[15]? (tmp < 3'b110) ? tmp : 'b110;
//    always_comb begin 
//        if(OFM[15]) 
//        OFM_active = 0 ;
//        else 
//           OFM_active = OFM;
//    end
    always_ff@(posedge clk or negedge reset_n) begin
        if(~reset_n) begin
            OFM_active <= 0;
        end
        else begin
            if(OFM < 0) OFM_active <= 0 ; 
            else begin
                if(OFM > 384) OFM_active <= 384 ; 
                else OFM_active <= OFM;
            end
        end
    end
   // assign OFM_active = OFM;

endmodule