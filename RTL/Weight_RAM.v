module Weight_Ram #(
    parameter DATA_WIDTH = 16,
    parameter PE_SIZE     = 4,
    parameter DEPTH      = 280
)(
    input  wire                         clk,
    input  wire                         rst_n,

    // Ghi (PIO tu wrapper)
    input  wire                          we,
    input  wire [$clog2(DEPTH)-1:0]      waddr,
    input  wire [DATA_WIDTH*PE_SIZE-1:0] wdata,

    // Doc (tu controller)
    input  wire                          rd_en,
    input  wire [$clog2(DEPTH)-1:0]      raddr,
    output reg  [DATA_WIDTH*PE_SIZE-1:0] rdata,
    output reg                           rvalid
);

    (* ram_style = "block" *)
    reg [DATA_WIDTH*PE_SIZE-1:0] mem [0:DEPTH-1];

    // Khong co reset tren mem va rdata (de tool suy luan duoc block RAM)
    always @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
        if (rd_en)
            rdata <= mem[raddr];
    end

    // rvalid: chi co thanh ghi nay moi co reset
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) 
            rvalid <= 1'b0;
        else
            rvalid <= rd_en;
    end

endmodule