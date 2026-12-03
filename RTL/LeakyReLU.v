`timescale 1ns / 1ps

module LeakyReLU #(
    parameter DATA_WIDTH  = 16,
    parameter FRACTIONAL  = 8
)(
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          EN_Relu,   // giống EN_Relu hiện có: 0 -> truyền thẳng, 1 -> áp dụng Leaky ReLU
    input  wire [1:0]                    mode_ReLU,     // mode_ReLU = 0 -> 0.6 (154), mode_ReLU = 1 -> 0.5 (128), mode_ReLU = 2 -> 0.4 (102)
    input  wire signed [DATA_WIDTH-1:0]  data_in,   // ví dụ: reg_Bias (PE_array.v) hoặc FC_bias (data_path.v)
    output reg  signed [DATA_WIDTH-1:0]  data_out
);

    // ---- Nhánh dương: delay data_in 1 chu kỳ để cùng thời điểm với neg_branch
    reg signed [DATA_WIDTH-1:0] data_in_delay;
    reg bit_sign_delay; 
    reg EN_Relu_delay;

    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            data_in_delay  <= 0;
            bit_sign_delay <= 0;
            EN_Relu_delay  <= 0;
        end
        else begin
            data_in_delay  <= data_in;
            bit_sign_delay <= data_in[DATA_WIDTH-1];
            EN_Relu_delay  <= EN_Relu;
        end
    end

    // ---- Nhánh âm: alpha * x -> 1 chu kỳ pipeline
    reg signed [DATA_WIDTH-1:0] neg_branch;
    wire signed [2*DATA_WIDTH-1:0] neg_product;            // 32-bit, đủ rộng, không bị cắt
    wire signed [2*DATA_WIDTH-1:0] data_in_ext = data_in;  // tự mở rộng dấu
    assign neg_product = (mode_ReLU == 2'd0) ? ((data_in_ext << 7) + (data_in_ext << 4) + (data_in_ext << 3) + (data_in_ext << 1)) :
                         (mode_ReLU == 2'd1) ? (data_in_ext << 7) :
                         (mode_ReLU == 2'd2) ? ((data_in_ext << 6) + (data_in_ext << 5) + (data_in_ext << 2) + (data_in_ext << 1)) : data_in_ext;

    always @(posedge clk or negedge rst_n) begin
        if (~rst_n)
            neg_branch <= 0;
        else if (EN_Relu)
            neg_branch <= neg_product >>> FRACTIONAL; 
    end
    
    // Chọn kết quả
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n)
            data_out <= 0;
        else begin
            if (~EN_Relu_delay)
                data_out <= data_in_delay;   // Leaky ReLU tắt -> truyền thẳng (vẫn giữ pipeline 1 chu kỳ)
            else if (bit_sign_delay)
                data_out <= neg_branch;   // x < 0  -> alpha * x
            else
                data_out <= data_in_delay;   // x >= 0 -> giữ nguyên x
        end
    end

endmodule

/*
- Module này KHÔNG đặt bên trong từng PE (không nhân theo DEPTH), chỉ chèn 1 lần
  tại điểm tổng hợp cuối (sau reg_Bias trong PE_array.v, và sau FC_bias trong data_path.v).
===> Tổng cộng 2 chu kỳ (2 cạnh lên) từ lúc data_in vào đến khi data_out ra.
*/
