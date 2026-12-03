`timescale 1ns / 1ps
module top_design #(
    parameter DATA_WIDTH   = 16,
    parameter FRACTIONAL   = 8,              
    parameter NUM_PE       = 4,
    parameter PE_SIZE      = 4,
    parameter SIZE_RAM0    = 15360,
    parameter SIZE_RAM1    = 61440,
    parameter SIZE_WRAM    = 280,
    parameter FIFO_DEPTH   = 240,
    parameter INPUT_PIXELS = 15360
)(
    input  wire                              clk,
    input  wire                              rst_n,
    input  wire                              start,

    // Nap anh vao RAM_0
    input  wire                              wr_en_input,
    input  wire [DATA_WIDTH-1:0]             data_in_pixel,
    output wire                              full_write_pixel,

    // Nap weight vao PE array
    input  wire                              wr_en_weight,
    input  wire [8:0]                        load_weight_addr,
    input  wire [PE_SIZE*DATA_WIDTH-1:0]     data_in_weight,

    // Ket qua
    output wire                              label,
    output wire                              done_valid,
    output wire [DATA_WIDTH-1:0]             result_sf0,
    output wire [DATA_WIDTH-1:0]             result_sf1,

    output wire [3:0]                        cur_state
);

localparam IDX_W = $clog2(SIZE_RAM1) + 1;    // = IDX_RAM1 cua data_path
localparam IDX_WEIGHT = $clog2(SIZE_WRAM);  // = IDX_RAM cua weight_ram

wire                          ram_sel;
wire                          dense_layer;
wire                          start_layer;
wire [IDX_W-1:0]              w_start_idx;
wire signed [IDX_W-1:0]       w_step_in;
wire [DATA_WIDTH-1:0]         w_len_in;
wire signed [IDX_W-1:0]       w_step_out;
wire [DATA_WIDTH-1:0]         w_total;
wire signed [IDX_W-1:0]       start_read_addr;
wire signed [9:0]             offset;
wire [DATA_WIDTH-1:0]         moving;
wire signed [IDX_W-1:0]       num_col;
wire                          Padding_EN;
wire signed [IDX_W-1:0]       col_start;
wire signed [9:0]             col_step;
wire                          start_section;
wire                          r_en;
wire                          set_to_zero_PE;
wire                          first_group;
wire                          last_group;
wire                          EN_Relu;
wire [1:0]                    mode_ReLU;
wire                          EN_avgpool;
wire                          pool_sel;
wire                          predict;
wire                          valid_PE_array;
wire                          done_write;
wire                          mode;
wire                          full_weight;
wire                          weight_rd_en;
wire [IDX_WEIGHT-1:0]         weight_rd_addr;
wire [PE_SIZE*DATA_WIDTH-1:0] weight_rd_data;
wire                          weight_rd_valid;

assign done_valid = predict;

controller #(
    .DATA_WIDTH(DATA_WIDTH),
    .IDX_WIDTH(IDX_W),
    .WADDR_WIDTH(IDX_WEIGHT)
) controller_inst (
    .clk(clk),
    .rst_n(rst_n),
    .start(start),

    .full_write_pixel(full_write_pixel),
    .full_weight(full_weight),
    .valid_PE_array(valid_PE_array),
    .done_write(done_write),

    .ram_sel(ram_sel),
    .dense_layer(dense_layer),
    .start_layer(start_layer),
    .w_start_idx(w_start_idx),
    .w_step_in(w_step_in),
    .w_len_in(w_len_in),
    .w_step_out(w_step_out),
    .w_total(w_total),

    .start_read_addr(start_read_addr),
    .offset(offset),
    .moving(moving),
    .num_col(num_col),
    .Padding_EN(Padding_EN),
    .col_start(col_start),
    .col_step(col_step),
    .mode(mode),
    .start_section(start_section),
    .r_en(r_en),

    .set_to_zero_PE(set_to_zero_PE),
    .first_group(first_group),
    .last_group(last_group),

    .EN_Relu(EN_Relu),
    .mode_ReLU(mode_ReLU),
    .EN_avgpool(EN_avgpool),
    .pool_sel(pool_sel),
    .predict(predict),

    .weight_rd_en(weight_rd_en),
    .weight_addr(weight_rd_addr),

    .cur_state(cur_state)
);

data_path #(
    .DATA_WIDTH(DATA_WIDTH),
    .FRACTIONAL(FRACTIONAL),
    .NUM_PE(NUM_PE),
    .PE_SIZE(PE_SIZE),
    .SIZE_RAM0(SIZE_RAM0),
    .SIZE_RAM1(SIZE_RAM1),
    .FIFO_DEPTH(FIFO_DEPTH),
    .INPUT_PIXELS(INPUT_PIXELS)
) data_path_inst (
    .clk(clk),
    .rst_n(rst_n),

    .wr_en_input(wr_en_input),
    .data_in_pixel(data_in_pixel),
    .full_write_pixel(full_write_pixel),

    .valid_weight(weight_rd_valid),
    .data_in_weight(weight_rd_data),
    .full_weight(full_weight),

    .ram_sel(ram_sel),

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
    .all_done(),

    .set_to_zero_PE(set_to_zero_PE),
    .first_group(first_group),
    .last_group(last_group),
    .valid_PE_array(valid_PE_array),

    .EN_Relu(EN_Relu),
    .mode_ReLU(mode_ReLU),
    .EN_avgpool(EN_avgpool),
    .pool_sel(pool_sel),

    .start_layer(start_layer),
    .w_start_idx(w_start_idx),
    .w_step_in(w_step_in),
    .w_len_in(w_len_in),
    .w_step_out(w_step_out),
    .w_total(w_total),
    .done_write(done_write),

    .dense_layer(dense_layer),
    .predict(predict),
    .label(label),
    .result_sf0(result_sf0),
    .result_sf1(result_sf1)
);

Weight_Ram #(
    .DATA_WIDTH(DATA_WIDTH),
    .PE_SIZE(PE_SIZE),
    .DEPTH(SIZE_WRAM)
) weight_ram_inst (
    .clk(clk),
    .rst_n(rst_n),
    .we(wr_en_weight),
    .waddr(load_weight_addr),
    .wdata(data_in_weight),
    .rd_en(weight_rd_en),
    .raddr(weight_rd_addr),
    .rdata(weight_rd_data),
    .rvalid(weight_rd_valid)
);

endmodule