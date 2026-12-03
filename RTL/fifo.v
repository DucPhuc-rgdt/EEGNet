`timescale 1ns / 1ps

module fifo#(parameter LENGTH = 630, DATA_WIDTH = 16)
(
    input clk,
    input rst_n,   
    input push,
    input pop,
    input [DATA_WIDTH-1:0] data_in,
    output reg [DATA_WIDTH-1:0] data_out
);
  
(* ram_style = "block" *) reg [DATA_WIDTH-1:0] data [0:LENGTH-1];

localparam PTR_W = $clog2(LENGTH);
reg [PTR_W-1:0] pt_w;
reg [PTR_W-1:0] pt_r;

always @(posedge clk)
begin
        if (push)
            data[pt_w] <= data_in;
        data_out <= data[pt_r];
end    


always @(posedge clk or negedge rst_n)
begin
    if (~rst_n)
    begin
        pt_w <= 0;
        pt_r <= 0;
    end
    else
    begin
        if (push)
        begin
            if (pt_w==LENGTH-1) 
                pt_w <= 0;
            else 
                pt_w <= pt_w + 1;
        end
        if (pop)
        begin
            if (pt_r==LENGTH-1)
                pt_r <= 0;
            else 
                pt_r <= pt_r + 1;
        end
    end
end    

endmodule

/*
- tại sao LENGTH = 630?
- tại sao ko empty, ko full?
- Khi reset, chỉ reset chỉ số, không xóa data
*/