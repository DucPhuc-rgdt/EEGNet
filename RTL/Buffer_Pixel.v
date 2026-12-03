`timescale 1ns/1ps

// =====================================================================
// Buffer_Pixel: 4 bank BRAM (A,B,C,D) + Pixel_Counter
//
// - Bank i chua cac pixel co idx % 4 == i, dia chi trong bank = idx / 4.
// - Doc: moi lan doc 4 pixel lien tiep (1 dia chi chung + bu +1 cho bank "quay vong").
//   Pixel thu k cua nhom (k = 0..3) nam o bank (r_shift + k) % 4, r_shift = addr_start % 4:
//       r_shift = 0: out0=A, out1=B, out2=C, out3=D
//       r_shift = 1: out0=B, out1=C, out2=D, out3=A     (tuong tu cho 2, 3)
//   Neu padding_pos cua bank do = 1 (padding trai/phai) thi out_k = 0.
// - Moi luot doc luon du 16 pixel (khong con size_read): lane thua cua kernel
//   khong chia het 16 phai co weight = 0.
// - Do tre doc: r_en (T) -> r_en_A/addr_r/padding_pos/r_shift_out (T+1)
//               -> data_r cua BRAM (T+2)  ==> pad/shift/valid duoc tre them 1 nhip.
// - r_en = 0 -> out_0..3 = 0.
// =====================================================================
module Buffer_Pixel #(
    parameter SIZE       = 61440,
    parameter DATA_WIDTH = 16
)(
    input  wire                          clk,
    input  wire                          rst_n,

    input  wire signed [$clog2(SIZE):0]  start_read_addr,
    input  wire signed [9:0]             offset,
    input  wire [DATA_WIDTH-1:0]         moving,
    input  wire signed [$clog2(SIZE):0]  num_col,       
    input  wire                          Padding_EN,    
    input  wire signed [$clog2(SIZE):0]  col_start,     
    input  wire signed [9:0]             col_step,      
    input  wire                          mode,

    // Ghi
    input  wire                          w_en,
    input  wire [$clog2(SIZE):0]         write_idx,
    input  wire [DATA_WIDTH-1:0]         data_w,

    // Doc
    input  wire                          r_en,
    input  wire                          start_section,
    output reg                           all_done,
    output wire [DATA_WIDTH-1:0]         out_0,
    output wire [DATA_WIDTH-1:0]         out_1,
    output wire [DATA_WIDTH-1:0]         out_2,
    output wire [DATA_WIDTH-1:0]         out_3,
    output wire                          out_valid      

);

    localparam BANK_ADDR_WIDTH = $clog2(SIZE >> 2);

    wire [3:0]                 padding_pos;
    wire [1:0]                 r_shift_out;
    wire                       w_en_A, w_en_B, w_en_C, w_en_D;
    wire                       r_en_A, r_en_B, r_en_C, r_en_D;
    wire [BANK_ADDR_WIDTH-1:0] addr_w;
    wire [BANK_ADDR_WIDTH-1:0] addr_r_A, addr_r_B, addr_r_C, addr_r_D;
    wire [DATA_WIDTH-1:0]      data_r_A, data_r_B, data_r_C, data_r_D;
    wire [DATA_WIDTH-1:0]      data_bank [0:3];
    wire                       all_done_wire;

    reg  [DATA_WIDTH-1:0]      data_w_d;     
    reg  [3:0]                 pad_d;        
    reg  [1:0]                 shift_d;
    reg                        rvalid_d;

    assign out_valid = rvalid_d;

    assign data_bank[0] = data_r_A;
    assign data_bank[1] = data_r_B;
    assign data_bank[2] = data_r_C;
    assign data_bank[3] = data_r_D;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            data_w_d <= 0;
            pad_d    <= 4'b1111;
            shift_d  <= 2'b00;
            rvalid_d <= 1'b0;
            all_done <= 1'b0;
        end
        else begin
            data_w_d <= data_w;
            pad_d    <= padding_pos;
            shift_d  <= r_shift_out;
            rvalid_d <= r_en_A;      
            all_done <= all_done_wire;
        end
    end

    Pixel_Counter #(
        .DATA_WIDTH(DATA_WIDTH),
        .SIZE(SIZE)
    ) pixel_counter (
        .clk(clk),
        .rst_n(rst_n),
        .start_read_addr(start_read_addr),
        .offset(offset),
        .moving(moving),
        .num_col(num_col),
        .Padding_EN(Padding_EN),
        .col_start(col_start),
        .col_step(col_step),
        .mode(mode),
        .r_en(r_en),
        .start_section(start_section),
        .w_en(w_en),
        .write_idx(write_idx),
        .all_done(all_done_wire),
        .padding_pos(padding_pos),
        .r_shift_out(r_shift_out),
        .addr_r_A(addr_r_A),
        .addr_r_B(addr_r_B),
        .addr_r_C(addr_r_C),
        .addr_r_D(addr_r_D),
        .addr_w(addr_w),
        .w_en_A(w_en_A),
        .w_en_B(w_en_B),
        .w_en_C(w_en_C),
        .w_en_D(w_en_D),
        .r_en_A(r_en_A),
        .r_en_B(r_en_B),
        .r_en_C(r_en_C),
        .r_en_D(r_en_D)
    );

    BRAM #(.DATA_WIDTH(DATA_WIDTH), .SIZE(SIZE >> 2)) BRAM_A (
        .clk(clk), .w_en(w_en_A), .r_en(r_en_A),
        .addr_w(addr_w), .addr_r(addr_r_A), .data_w(data_w_d), .data_r(data_r_A)
    );

    BRAM #(.DATA_WIDTH(DATA_WIDTH), .SIZE(SIZE >> 2)) BRAM_B (
        .clk(clk), .w_en(w_en_B), .r_en(r_en_B),
        .addr_w(addr_w), .addr_r(addr_r_B), .data_w(data_w_d), .data_r(data_r_B)
    );

    BRAM #(.DATA_WIDTH(DATA_WIDTH), .SIZE(SIZE >> 2)) BRAM_C (
        .clk(clk), .w_en(w_en_C), .r_en(r_en_C),
        .addr_w(addr_w), .addr_r(addr_r_C), .data_w(data_w_d), .data_r(data_r_C)
    );

    BRAM #(.DATA_WIDTH(DATA_WIDTH), .SIZE(SIZE >> 2)) BRAM_D (
        .clk(clk), .w_en(w_en_D), .r_en(r_en_D),
        .addr_w(addr_w), .addr_r(addr_r_D), .data_w(data_w_d), .data_r(data_r_D)
    );

    // Bank chua pixel thu k cua nhom = (shift_d + k) % 4 (cong 2 bit tu quay vong)
    wire [1:0] sel0 = shift_d;
    wire [1:0] sel1 = shift_d + 2'd1;
    wire [1:0] sel2 = shift_d + 2'd2;
    wire [1:0] sel3 = shift_d + 2'd3;

    // padding_pos duoc danh chi so theo BANK vat ly (bit0=A ... bit3=D)
    assign out_0 = (~rvalid_d | pad_d[sel0]) ? {DATA_WIDTH{1'b0}} : data_bank[sel0];
    assign out_1 = (~rvalid_d | pad_d[sel1]) ? {DATA_WIDTH{1'b0}} : data_bank[sel1];
    assign out_2 = (~rvalid_d | pad_d[sel2]) ? {DATA_WIDTH{1'b0}} : data_bank[sel2];
    assign out_3 = (~rvalid_d | pad_d[sel3]) ? {DATA_WIDTH{1'b0}} : data_bank[sel3];

endmodule