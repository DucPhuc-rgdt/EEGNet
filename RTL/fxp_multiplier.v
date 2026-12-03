module fxp_multiplier #(
    parameter DATA_WIDTH = 16,
    parameter FRACTIONAL = 8
)(
    input  wire clk,
    input  wire rst_n,
    input  wire signed [DATA_WIDTH-1:0] multiplicand,
    input  wire signed [DATA_WIDTH-1:0] multiplier,
    output reg  signed [DATA_WIDTH-1:0] product
);

    reg signed [DATA_WIDTH-1:0] a_reg, b_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_reg <= 0;
            b_reg <= 0;
        end
        else begin
            a_reg <= multiplicand;
            b_reg <= multiplier;
        end
    end

    (* use_dsp = "yes" *)
    wire signed [2*DATA_WIDTH-1:0] prod_wire;
    assign prod_wire = a_reg * b_reg;

    always @(posedge clk) begin
            product <= prod_wire >>> FRACTIONAL;
    end

endmodule
