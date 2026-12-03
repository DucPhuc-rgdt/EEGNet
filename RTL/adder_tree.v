module adder_tree #(
    parameter integer DATA_WIDTH = 32
)(
    input  wire [DATA_WIDTH-1:0] in0,
    input  wire [DATA_WIDTH-1:0] in1,
    input  wire [DATA_WIDTH-1:0] in2,
    input  wire [DATA_WIDTH-1:0] in3,
    input  wire [DATA_WIDTH-1:0] in4,
    output wire [DATA_WIDTH-1:0] out_sum   
);

    wire [DATA_WIDTH-1:0] a_ext = {{2{1'b0}}, in0}; 
    wire [DATA_WIDTH-1:0] b_ext = {{2{1'b0}}, in1};
    wire [DATA_WIDTH-1:0] c_ext = {{2{1'b0}}, in2};

    wire [DATA_WIDTH-1:0] s1 = a_ext ^ b_ext ^ c_ext; 
    wire [DATA_WIDTH-1:0] c1 = ( (a_ext & b_ext) | (b_ext & c_ext) | (a_ext & c_ext) ) << 1;

    wire [DATA_WIDTH-1:0] d_ext = {{2{1'b0}}, in3};
    wire [DATA_WIDTH-1:0] e_ext = {{2{1'b0}}, in4};

    wire [DATA_WIDTH-1:0] s2 = d_ext ^ e_ext ^ s1;
    wire [DATA_WIDTH-1:0] c2 = ( (d_ext & e_ext) | (e_ext & s1) | (d_ext & s1) ) << 1;

    wire [DATA_WIDTH-1:0] carry_sum = c1 + c2;
    wire [DATA_WIDTH-1:0] final_sum  = s2 + carry_sum;

    assign out_sum = final_sum;

endmodule

/*
- số bit của sum = số bit toán hạng
*/
