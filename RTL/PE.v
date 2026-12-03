`timescale 1ns / 1ps


module PE#(parameter DATA_WIDTH = 16,KERNEL_SIZE = 5, DEPTH = 4, FRACTIONAL = 8)
(
    input wire clk,
    input wire rst_n,
    input wire [DEPTH*DATA_WIDTH-1:0] pixel,
    input wire [DEPTH*DATA_WIDTH-1:0] weight,
    output [DATA_WIDTH-1:0]           out_PE
);

wire [DATA_WIDTH-1:0] out_multiplier [0:DEPTH-1];
genvar i;

generate   
    for (i = 0; i < DEPTH; i=i+1) begin: fxp_multiplier_generate
        fxp_multiplier #(DATA_WIDTH, FRACTIONAL) fxp_multiplier_instance (
            .clk(clk),
            .rst_n(rst_n),
            .multiplicand(pixel[i*DATA_WIDTH+: DATA_WIDTH]),
            .multiplier(weight[i*DATA_WIDTH+: DATA_WIDTH]),
            .product(out_multiplier[i])
        );
    end
endgenerate   

adder_tree #(DATA_WIDTH) adder_tree_inst(out_multiplier[0],out_multiplier[1],out_multiplier[2],out_multiplier[3], 16'd0 ,out_PE);

endmodule
