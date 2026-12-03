`timescale 1ns / 1ps

// =====================================================================
// không có tín hiệu bắt đầu, PE_Array sẽ chỉ cho out_valid khi full_pixel = 1 và full_weight = 1
// =====================================================================
module PE_Array #(parameter DATA_WIDTH = 16, NUM_PE = 4, PE_SIZE = 4, FRACTIONAL = 10)
(
    input wire clk,
    input wire rst_n,
    input wire set_to_zero,        // Reset toan bo: xoa weight + pixel + pipeline (dung khi doi sang kernel/depth khac)
    input wire mode,               // 0: nap 4 pixel/PE; 1: sliding window, 1 pixel/chu ky

    input wire [DATA_WIDTH-1:0]              previous_psum,   // previous_sum (tu FIFO trong data_path.v) cong vao adder_tree cung
                                                                // 4 nhanh PE. Phai co mat o T+2 de reg_previous_sum lay mau,
                                                                // sau do duoc cong cung reg_out_PE o T+3.

    input wire                               valid_pixel,
    input wire [PE_SIZE*DATA_WIDTH-1:0]      pixel,
    input wire                               valid_weight,
    input wire [PE_SIZE*DATA_WIDTH-1:0]      weight,

    output reg                               full_weight,
    output reg                               full_pixel,       // xung 1 chu ky (chu ky T): reg_pixel dang giu du 1 window
    output wire                              window_start,     // = start_last_PE: xung 1 chu ky o chu ky T (weight da san sang)
    output reg                               valid_PE_array,   // xung 1 chu ky: bao out_PE_array vua cong don xong cho 1 cua so (window)
    output reg [DATA_WIDTH-1:0]              out_PE_array
);

localparam ADDR = (NUM_PE > 1) ? $clog2(NUM_PE) : 1;
localparam PIXEL_COUNT_WIDTH = $clog2(NUM_PE*PE_SIZE + 1);

reg [PE_SIZE*DATA_WIDTH-1:0] reg_weight [0:NUM_PE-1];
reg [DATA_WIDTH-1:0] reg_pixel [0:NUM_PE*PE_SIZE-1];
reg [ADDR-1:0] addr_weight, addr_pixel;
reg [PIXEL_COUNT_WIDTH-1:0] pixel_count;
integer p;

wire [DATA_WIDTH-1:0]  out_PE [0:NUM_PE-1];
wire                   valid_sum;
wire                   start_last_PE;
reg                    full_pixel_d;
wire [DATA_WIDTH-1:0]  sum_PE_array;
wire                   sliding_mode = (mode === 1'b1);


// Nap weight: chi nap 1 lan cho ca kernel, GIU NGUYEN qua nhieu lan
always @(posedge clk or negedge rst_n) begin
    if (!rst_n || set_to_zero) begin
        addr_weight <= 0;
        full_weight <= 1'b0;
        for (p = 0; p < NUM_PE; p = p + 1)
            reg_weight[p] <= 0;
    end
    else if (valid_weight) begin
        //{weight3, weight2, weight1, weight0}
        reg_weight[addr_weight] <= weight;
        addr_weight <= addr_weight + 1'b1;
        if (addr_weight == NUM_PE-1)
            full_weight <= 1'b1;
    end
end

//==================================================================
// Nap 1 cua so pixel (NUM_PE lan nap):
//  - Bi xoa boi set_to_zero (doi kernel / doi group weight).
//  - full_pixel len 1 dung 1 chu ky (chu ky T) khi nap xong pixel cuoi.
//  - Chu ky T: window da day duoc bo nhan chot o canh cuoi chu ky T, nen co the
//    ghi de reg_pixel ngay: neu valid_pixel = 1 thi nap luon pixel dau cua window ke tiep.
//==================================================================
always @(posedge clk or negedge rst_n) begin
    if (!rst_n || set_to_zero) begin
        addr_pixel <= 0;
        full_pixel <= 1'b0;
        pixel_count <= 0;
        for (p = 0; p < NUM_PE*PE_SIZE; p = p + 1)
            reg_pixel[p] <= 0;
    end
    else if (sliding_mode) begin
        if (valid_pixel) begin
            for (p = 0; p < NUM_PE*PE_SIZE-1; p = p + 1)
                reg_pixel[p] <= reg_pixel[p+1];
            reg_pixel[NUM_PE*PE_SIZE-1] <= pixel[0+:DATA_WIDTH];
            if (pixel_count < NUM_PE*PE_SIZE)
                pixel_count <= pixel_count + 1'b1;              // ở mode 1, khi full pixel thì pixel_count không đếm nữa
            full_pixel <= (pixel_count >= NUM_PE*PE_SIZE-1);
        end else begin
            full_pixel <= 1'b0;
        end
    end
    else begin
        pixel_count <= 0;
        if (full_pixel) begin
            full_pixel <= 1'b0;
            if (valid_pixel) begin
                for (p = 0; p < PE_SIZE; p = p + 1)
                    reg_pixel[p] <= pixel[p*DATA_WIDTH+:DATA_WIDTH];
                addr_pixel <= 1;
            end
            else
                addr_pixel <= 0;
        end
        else if (valid_pixel) begin
            for (p = 0; p < PE_SIZE; p = p + 1)
                reg_pixel[addr_pixel*PE_SIZE+p] <= pixel[p*DATA_WIDTH+:DATA_WIDTH];
            addr_pixel <= addr_pixel + 1'b1;
            if (addr_pixel == NUM_PE-1) full_pixel <= 1'b1;
        end
    end
end

// Phat xung start_last_PE (1 chu ky) ngay khi vua nap xong 1 cua so
always @(posedge clk or negedge rst_n) begin
    if (!rst_n || set_to_zero)
        full_pixel_d <= 1'b0;
    else
        full_pixel_d <= full_pixel;
end

assign start_last_PE = full_weight & full_pixel & (sliding_mode ? 1'b1 : ~full_pixel_d);
assign window_start  = start_last_PE;

genvar g;
generate
    for (g = 0; g < NUM_PE; g = g + 1) begin : gen_PE
        wire [PE_SIZE*DATA_WIDTH-1:0] pe_pixels;
        genvar lane;
        for (lane = 0; lane < PE_SIZE; lane = lane + 1) begin : gen_lane
            assign pe_pixels[lane*DATA_WIDTH+:DATA_WIDTH] = reg_pixel[g*PE_SIZE+lane];
        end
        // phải assign như này để dễ truyền vào PE
        PE #(DATA_WIDTH, NUM_PE, PE_SIZE, FRACTIONAL) inst_PE (
            .clk(clk),
            .rst_n(rst_n),
            .pixel(pe_pixels),
            .weight(reg_weight[g]),
            .out_PE(out_PE[g])
        );
    end
endgenerate

reg signed [DATA_WIDTH-1:0] reg_out_PE [0:NUM_PE-1];
reg signed [DATA_WIDTH-1:0] reg_previous_sum;
integer i;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n || set_to_zero) begin
        for (i = 0; i < NUM_PE; i = i + 1)
            reg_out_PE[i] <= 0;
        reg_previous_sum <= 0;
    end
    else begin
        for (i = 0; i < NUM_PE; i = i + 1)
            reg_out_PE[i] <= out_PE[i];
        reg_previous_sum <= previous_psum;
    end
end

adder_tree #(DATA_WIDTH) adder_tree_inst (
    .in0(reg_out_PE[0]),
    .in1(reg_out_PE[1]),
    .in2(reg_out_PE[2]),
    .in3(reg_out_PE[3]),
    .in4(reg_previous_sum),
    .out_sum(sum_PE_array)
);

delay_value #(1,2) delay_valid_PEA (
    .clk(clk),
    .set_to_zero(set_to_zero),
    .input_delay(start_last_PE),
    .output_delay(valid_sum)
);

// Chot ket qua cong don + bao valid dung 1 window (1 chu ky sau valid_sum).
always @(posedge clk or negedge rst_n) begin
    if (!rst_n || set_to_zero) begin
        out_PE_array   <= 0;
        valid_PE_array <= 1'b0;
    end
    else begin
        valid_PE_array <= valid_sum;
        if (valid_sum)
            out_PE_array <= sum_PE_array;
    end
end

endmodule
