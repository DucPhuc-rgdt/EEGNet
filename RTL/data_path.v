module data_path #(
    parameter DATA_WIDTH   = 16,
    parameter FRACTIONAL   = 8,                  // Q8.8
    parameter NUM_PE       = 4,                  
    parameter PE_SIZE      = 4,
    parameter SIZE_RAM0    = 15360,
    parameter SIZE_RAM1    = 61440,
    parameter FIFO_DEPTH   = 240,
    parameter INPUT_PIXELS = 15360,              // so pixel anh nap vao RAM_0 (64 x 240)
    parameter IDX_RAM0       = $clog2(SIZE_RAM0) + 1,
    parameter IDX_RAM1       = $clog2(SIZE_RAM1) + 1
)(
    input  wire                              clk,
    input  wire                              rst_n,

    // ---- Nap anh ban dau vao RAM_0
    input  wire                              wr_en_input,
    input  wire [DATA_WIDTH-1:0]             data_in_pixel,
    output reg                               full_write_pixel,   

    // ---- Nap weight vao PEA
    input  wire                              valid_weight,
    input  wire [PE_SIZE*DATA_WIDTH-1:0]     data_in_weight,
    output wire                              full_weight,

    // ---- Ping-pong
    input  wire                              ram_sel,

    input  wire signed [IDX_RAM1-1:0]        start_read_addr,
    input  wire signed [9:0]                 offset,
    input  wire [DATA_WIDTH-1:0]             moving,
    input  wire signed [IDX_RAM1-1:0]        num_col,            // so cot cua 1 hang 
    input  wire                              Padding_EN,         
    input  wire signed [IDX_RAM1-1:0]        col_start,          // cot cua pixel dau tien, co the am
    input  wire signed [9:0]                 col_step,           // do tang cot moi pass
    input  wire                              mode,
    input  wire                              r_en,
    input  wire                              start_section,
    output wire                              all_done,           // RAM nguon da doc xong 1 luot (moving pass)

    // ---- PE array + FIFO
    input  wire                              set_to_zero_PE,
    input  wire                              first_group,
    input  wire                              last_group,
    output wire                              valid_PE_array,

    // ---- LeakyReLU, AvgPool
    input  wire                              EN_Relu,            
    input  wire signed [1:0]                 mode_ReLU,              
    input  wire                              EN_avgpool,         
    input  wire                              pool_sel,           // 0: (1,3), 1: (1,8)

    // ---- Bo address write (2 cap: trong / ngoai)
    //   idx = w_col_base + i * w_step_in           (i = 0 .. w_len_in-1)
    //   het w_len_in mau: w_col_base += w_step_out, i = 0
    //   Ghi tuan tu: w_step_in = 1, w_len_in >= w_total.
    //   Conv1 ra theo cot: w_step_in = 240, w_len_in = 64, w_step_out = 1.
    input  wire                              start_layer,
    input  wire [IDX_RAM1-1:0]               w_start_idx,
    input  wire [IDX_RAM1-1:0]               w_step_in,
    input  wire [DATA_WIDTH-1:0]             w_len_in,
    input  wire [IDX_RAM1-1:0]               w_step_out,
    input  wire [DATA_WIDTH-1:0]             w_total,            // tong output cua layer
    output reg                               done_write,         // muc 1 khi da nhan du w_total mau (giu den start_layer)

    // ---- Dense
    input  wire                              dense_layer,        // 1: mau ra chot vao result_sf0/1, khong ghi RAM
    input  wire                              predict,
    output wire                              label,
    output wire [DATA_WIDTH-1:0]             result_sf0,
    output wire [DATA_WIDTH-1:0]             result_sf1
);

//==================================================================
// Nap anh ban dau vao RAM_0
//==================================================================
reg [IDX_RAM0-1:0] load_idx;

always @(posedge clk or negedge rst_n) begin
    if (~rst_n) begin
        load_idx         <= 0;
        full_write_pixel <= 1'b0;
    end
    else if (wr_en_input) begin
        full_write_pixel <= (load_idx == INPUT_PIXELS-1);
        load_idx         <= (load_idx == INPUT_PIXELS-1) ? {IDX_RAM0{1'b0}} : (load_idx + 1'b1);
    end
end

//==================================================================
// Hai RAM ping-pong
//==================================================================
wire [DATA_WIDTH-1:0]     r0_o0, r0_o1, r0_o2, r0_o3;
wire [DATA_WIDTH-1:0]     r1_o0, r1_o1, r1_o2, r1_o3;
wire                      r0_valid, r1_valid, r0_done, r1_done;
    
wire [DATA_WIDTH-1:0]     pool_data;
wire                      pool_valid;
    
wire                      layer_w_en = pool_valid & ~dense_layer;   // ghi mau ra vao RAM dich
reg signed [IDX_RAM1-1:0] w_idx;

// RAM_0: ghi anh (nap ban dau) hoac ket qua layer (ram_sel = 1)
wire                  w_en0   = wr_en_input | (layer_w_en & ram_sel);
wire [IDX_RAM0-1:0]   w_idx0  = wr_en_input ? load_idx : w_idx[IDX_RAM0-1:0];
wire [DATA_WIDTH-1:0] w_data0 = wr_en_input ? data_in_pixel : pool_data;

// RAM_1: chi ghi ket qua layer (ram_sel = 0)
wire                  w_en1    = layer_w_en & ~ram_sel;

Buffer_Pixel #(.SIZE(SIZE_RAM0), .DATA_WIDTH(DATA_WIDTH)) ram0 (
    .clk(clk),
    .rst_n(rst_n),
    .start_read_addr(start_read_addr[IDX_RAM0-1:0]),
    .offset(offset),
    .moving(moving),
    .num_col(num_col[IDX_RAM0-1:0]),
    .Padding_EN(Padding_EN),
    .col_start(col_start[IDX_RAM0-1:0]),
    .col_step(col_step),
    .mode(mode),
    .w_en(w_en0),
    .write_idx(w_idx0),
    .data_w(w_data0),
    .r_en(r_en & ~ram_sel),
    .start_section(start_section),
    .all_done(r0_done),
    .out_0(r0_o0),
    .out_1(r0_o1),
    .out_2(r0_o2),
    .out_3(r0_o3),
    .out_valid(r0_valid)
);

Buffer_Pixel #(.SIZE(SIZE_RAM1), .DATA_WIDTH(DATA_WIDTH)) ram1 (
    .clk(clk),
    .rst_n(rst_n),
    .start_read_addr(start_read_addr[IDX_RAM1-1:0]),
    .offset(offset),
    .moving(moving),
    .num_col(num_col[IDX_RAM1-1:0]),
    .Padding_EN(Padding_EN),
    .col_start(col_start[IDX_RAM1-1:0]),
    .col_step(col_step),
    .mode(mode),
    .w_en(w_en1),
    .write_idx(w_idx[IDX_RAM1-1:0]),
    .data_w(pool_data),
    .r_en(r_en & ram_sel),
    .start_section(start_section),
    .all_done(r1_done),
    .out_0(r1_o0),
    .out_1(r1_o1),
    .out_2(r1_o2),
    .out_3(r1_o3),
    .out_valid(r1_valid)
);

// Chon RAM nguon (ram_sel on dinh trong 1 layer nen khong can tre)
wire [DATA_WIDTH-1:0] pix0 = ram_sel ? r1_o0 : r0_o0;
wire [DATA_WIDTH-1:0] pix1 = ram_sel ? r1_o1 : r0_o1;
wire [DATA_WIDTH-1:0] pix2 = ram_sel ? r1_o2 : r0_o2;
wire [DATA_WIDTH-1:0] pix3 = ram_sel ? r1_o3 : r0_o3;
wire                  pixel_valid = ram_sel ? r1_valid : r0_valid;
assign                all_done    = ram_sel ? r1_done  : r0_done;

wire [PE_SIZE*DATA_WIDTH-1:0] pixel_bus = {pix3, pix2, pix1, pix0};

//==================================================================
// PE array + FIFO (previous_sum)
//==================================================================
wire                   window_start;
wire [DATA_WIDTH-1:0]  pea_out;
wire [DATA_WIDTH-1:0]  fifo_dout;
wire [DATA_WIDTH-1:0]  prev_psum;
wire                   first_group_t2;   // first_group tai chu ky T, tre den T+2
wire                   last_group_t3;    // last_group  tai chu ky T, tre den T+3 (cung valid_PE_array)
reg                    fifo_pop;
wire                   fifo_push;
wire                   full_pixel_PEA;

delay_value #(1,1) delay_first_group (.clk(clk), .set_to_zero(1'b0), .input_delay(first_group), .output_delay(first_group_t2));
delay_value #(1,2) delay_last_group  (.clk(clk), .set_to_zero(1'b0), .input_delay(last_group),  .output_delay(last_group_t3));

always @(posedge clk or negedge rst_n) begin
    if (~rst_n) 
        fifo_pop <= 1'b0;
    else
        fifo_pop <= window_start & ~first_group;
end

assign fifo_push = valid_PE_array & ~last_group_t3;
assign prev_psum = first_group_t2 ? {DATA_WIDTH{1'b0}} : fifo_dout;

fifo #(FIFO_DEPTH, DATA_WIDTH) fifo_inst (
    .clk(clk),
    .rst_n(rst_n),
    .push(fifo_push),
    .pop(fifo_pop),
    .data_in(pea_out),
    .data_out(fifo_dout)
);

PE_Array #(DATA_WIDTH, NUM_PE, PE_SIZE, FRACTIONAL) pea_inst (
    .clk(clk),
    .rst_n(rst_n),
    .set_to_zero(set_to_zero_PE),
    .mode(mode),
    .previous_psum(prev_psum),
    .valid_pixel(pixel_valid),
    .pixel(pixel_bus),
    .valid_weight(valid_weight),
    .weight(data_in_weight),
    .full_weight(full_weight),
    .full_pixel(full_pixel_PEA),
    .window_start(window_start),
    .valid_PE_array(valid_PE_array),
    .out_PE_array(pea_out)
);

//==================================================================
// LeakyReLU (2 chu ky) -> AvgPool
//==================================================================
wire                          lr_valid_in = valid_PE_array & last_group_t3;
wire                          lr_valid_out;
wire signed [DATA_WIDTH-1:0]  out_relu;

delay_value #(1,1) delay_lr_valid (
    .clk(clk), 
    .set_to_zero(1'b0), 
    .input_delay(lr_valid_in), 
    .output_delay(lr_valid_out));

LeakyReLU #(DATA_WIDTH, FRACTIONAL) leaky_inst (
    .clk(clk),
    .rst_n(rst_n),
    .EN_Relu(EN_Relu),
    .mode_ReLU(mode_ReLU),
    .data_in(pea_out),
    .data_out(out_relu)
);

AvgPool #(DATA_WIDTH) avgpool_inst (
    .clk(clk),
    .rst_n(rst_n),
    .set_to_zero(start_layer),
    .EN_avgpool(EN_avgpool),
    .pool_sel(pool_sel),
    .valid_in(lr_valid_out),
    .data_in(out_relu),
    .valid_out(pool_valid),
    .data_out(pool_data)
);

//==================================================================
// Bo address write (2 cap) + dem tong so mau + chot ket qua Dense
//==================================================================
reg signed [IDX_RAM1-1:0] w_col_base;
reg [DATA_WIDTH-1:0]    w_cnt_in;
reg [DATA_WIDTH-1:0]    w_cnt_total;

reg signed [DATA_WIDTH-1:0] result_sf [0:1];
reg                         res_idx;

always @(posedge clk or negedge rst_n) begin
    if (~rst_n) begin
        w_idx       <= 0;
        w_col_base  <= 0;
        w_cnt_in    <= 0;
        w_cnt_total <= 0;
        done_write  <= 1'b0;
        result_sf[0] <= 0;
        result_sf[1] <= 0;
        res_idx     <= 1'b0;
    end
    else if (start_layer) begin
        w_idx       <= w_start_idx;
        w_col_base  <= w_start_idx;
        w_cnt_in    <= 0;
        w_cnt_total <= 0;
        done_write  <= 1'b0;
        res_idx     <= 1'b0;
    end
    else if (pool_valid) begin
        // Dense: chot vao result_sf, khong ghi RAM
        if (dense_layer) begin
            result_sf[res_idx] <= pool_data;
            res_idx            <= ~res_idx;
        end

        w_cnt_total <= w_cnt_total + 1'b1;
        if (w_cnt_total == w_total - 1'b1)
            done_write <= 1'b1;

        // Cap dia chi cho mau ke tiep (mau hien tai dung w_idx)
        if (w_cnt_in == w_len_in - 1'b1) begin
            w_cnt_in   <= 0;
            w_col_base <= w_col_base + w_step_out;
            w_idx      <= w_col_base + w_step_out;
        end
        else begin
            w_cnt_in <= w_cnt_in + 1'b1;
            w_idx    <= w_idx + w_step_in;
        end
    end
end

assign result_sf0 = result_sf[0];
assign result_sf1 = result_sf[1];
assign label      = predict ? (result_sf[0] < result_sf[1]) : 1'b0;

endmodule