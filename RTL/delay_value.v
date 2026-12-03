`timescale 1ns / 1ps

module delay_value#(parameter DELAY_WIDTH = 1, DELAY_LEN = 8)
(   
    input wire clk,
    input set_to_zero,
    input wire [DELAY_WIDTH-1:0] input_delay,
    output wire [DELAY_WIDTH-1:0] output_delay
);

integer i;
reg [DELAY_WIDTH-1:0] shift_reg [0:DELAY_LEN];

always @(posedge clk)
begin
    if (set_to_zero)
    begin
        for (i = 0; i <= DELAY_LEN; i=i+1)
            shift_reg[i] <= 0;
    end
    else
    begin
        shift_reg[0] <= input_delay;
        for (i = 1; i <= DELAY_LEN; i=i+1)
            shift_reg[i] <= shift_reg[i-1];
    end
end

assign output_delay = shift_reg[DELAY_LEN];

endmodule
