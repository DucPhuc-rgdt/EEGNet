module BRAM #(
    parameter DATA_WIDTH = 16,
    parameter SIZE = 61440
)(
    input  wire                     clk,
    input  wire                     w_en,  
    input  wire                     r_en,
    input  wire [$clog2(SIZE)-1:0]  addr_w,
    input  wire [$clog2(SIZE)-1:0]  addr_r,
    input  wire [DATA_WIDTH-1:0]    data_w,
    output reg  [DATA_WIDTH-1:0]    data_r
);

    (* ram_style = "block" *) 
    reg [DATA_WIDTH-1:0] mem [0:(SIZE- 1)];
    
    always @(posedge clk) begin 
        if (w_en == 1)       
            mem[addr_w] <= data_w;
        if (r_en == 1) 
            data_r <= mem[addr_r]; 
    end
endmodule

