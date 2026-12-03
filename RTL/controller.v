`timescale 1ns / 1ps

// =====================================================================
// controller (EEGNet) - viet lai theo Controller_Spec.md
//
// FSM chung cho moi layer:
//   IDLE -> S_LOAD_INPUT -> S_LAYER_INIT -> S_LAYER_START -> S_SETUP -> ZERO_PE -> WEIGHT
//        -> START -> READ -> NEXT -> (SETUP | FILTER_END | LAYER_END)
//   FILTER_END (chi L0): cho done_write cua filter vua xong -> LAYER_START (filter ke)
//   LAYER_END -> LAYER_INIT (layer ke) | PREDICT
//
// layer_id: 0 = L0 Conv2D, 1 = L1 DepthConv (64,1), 2 = L2.1 DepthConv (1,16),
//           3 = L2.2 Pointwise + AvgPool(1,8), 4 = Dense
//
// Bo dem: e (filter / kernel / neuron), row (hang, chi L0), wg (nhom 16 tap)
//   L0   : e = 0..3 (filter), row = 0..63, wg = 0..2 (3 nhom 16/16/8, khong bo nhom nao)
//          Moi luot quet = 1 HANG, mode sliding window (1 pixel / chu ky), 240 window / luot.
//          Moi filter: start_layer rieng (w_start_idx = e*15360), cho done_write truoc khi sang filter ke.
//   L1   : e = 0..7 (2 ma tran input), wg = 0..3, base_c = c*15360 (thanh ghi cong don)
//   L2.1 : e = 0..7 (so filter), wg = 0
//   L2.2 : e = 0..7 (so filter), wg = 0
//   Dense: e = 0..1 (neuron),    wg = 0..4
//
// Weight (weight RAM nam trong IP, Weight_Ram.v, 280 tu x 64 bit):
//   Trong S_WEIGHT controller phat weight_rd_en dung 4 nhip (wbeat = 0..3) cung weight_addr.
//   RAM doc dong bo -> valid_weight/weight toi PE_Array tre 1 nhip so voi weight_rd_en.
//   PE_Array tu dem 4 tu va bat full_weight -> controller roi S_WEIGHT (6 nhip / lan).
//   weight_addr = BASE[layer] + (grp_idx << 2) + wbeat,   grp_idx = e * so_nhom + wg
//     L0  : BASE 0   , grp_idx = 3e + wg  = e + (e<<1) + wg
//     L1  : BASE 48  , grp_idx = 4e + wg  = (e<<2) + wg
//     L2.1: BASE 176 , grp_idx = e
//     L2.2: BASE 208 , grp_idx = e
//     Dense: BASE 240, grp_idx = 5e + wg  = e + (e<<2) + wg
//
// =====================================================================
module controller #(
    parameter DATA_WIDTH = 16,
    parameter IDX_WIDTH      = 17,           // = $clog2(SIZE_RAM1) + 1 cua data_path
    parameter WADDR_WIDTH    = 9             // = $clog2(depth weight RAM) (512 tu)
)(
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          start,

    // ---- Trang thai tu data_path / testbench
    input  wire                          full_write_pixel,
    input  wire                          full_weight,
    input  wire                          valid_PE_array,
    input  wire                          done_write,

    // ---- Dieu khien data_path
    output reg                           ram_sel,
    output reg                           dense_layer,
    output wire                          start_layer,
    output reg  [IDX_WIDTH-1:0]          w_start_idx,
    output reg  signed [IDX_WIDTH-1:0]   w_step_in,
    output reg  [DATA_WIDTH-1:0]         w_len_in,
    output reg  signed [IDX_WIDTH-1:0]   w_step_out,
    output reg  [DATA_WIDTH-1:0]         w_total,

    output reg  signed [IDX_WIDTH-1:0]   start_read_addr,
    output reg  signed [9:0]             offset,
    output reg  [DATA_WIDTH-1:0]         moving,
    output reg  signed [IDX_WIDTH-1:0]   num_col,
    output reg                           Padding_EN,
    output reg  signed [IDX_WIDTH-1:0]   col_start,
    output reg  signed [9:0]             col_step,
    output reg                           mode,
    output wire                          start_section,
    output wire                          r_en,

    output wire                          set_to_zero_PE,
    output reg                           first_group,
    output reg                           last_group,

    output reg                           EN_Relu,
    output reg [1:0]                     mode_ReLU,
    output reg                           EN_avgpool,
    output reg                           pool_sel,
    output wire                          predict,

    // ---- Doc weight RAM (RAM doc dong bo, du lieu ve sau 1 nhip)
    output wire                          weight_rd_en,
    output wire [WADDR_WIDTH-1:0]        weight_addr,

    output wire [3:0]                    cur_state
);

localparam [3:0] S_IDLE          = 4'd0,
                 S_LOAD_INPUT    = 4'd1,
                 S_LAYER_INIT    = 4'd2,
                 S_LAYER_START   = 4'd3,
                 S_SETUP         = 4'd4,
                 S_ZERO_PE       = 4'd5,
                 S_WEIGHT        = 4'd6,
                 S_START         = 4'd7,
                 S_READ          = 4'd8,
                 S_NEXT          = 4'd9,
                 S_LAYER_END     = 4'd10,
                 S_PREDICT       = 4'd11,
                 S_END_FILTER_L0 = 4'd12;     // chi L0: cho ghi xong 15360 mau cua 1 filter

localparam [2:0] L0 = 3'd0, L1 = 3'd1, L21 = 3'd2, L22 = 3'd3, LD = 3'd4;

reg [3:0] state, next_state;
reg [2:0] layer_id;
reg [2:0] e;                       // filter / kernel / neuron
reg [2:0] wg;                      // weight_group -> nhom 16 weight thu may, 1 wg: chia làm 4 lần nạp
reg [7:0] row;                     // hang hien tai (L0: 0..63)
reg [DATA_WIDTH-1:0] cnt_valid;    // dem valid_PE_array trong 1 luot quet
reg signed [IDX_WIDTH-1:0] base_c;     // L0: e*15360 (idx bat dau ghi RAM_1) | L1: c*15360 (cong don)
reg signed [IDX_WIDTH-1:0] row_base;   // L0: row*240 (cong don)
reg [2:0] wbeat;                   // beat doc weight trong S_WEIGHT (0..3, =4: da phat du)

assign cur_state     = state;

assign start_layer     = (state == S_LAYER_START);
assign set_to_zero_PE  = (state == S_ZERO_PE);
assign start_section   = (state == S_START);
assign r_en            = (state == S_READ);
assign predict         = (state == S_PREDICT);

// Doc weight RAM: dung 4 nhip dau cua S_WEIGHT (wbeat = 0..3)
assign weight_rd_en    = (state == S_WEIGHT) & ~wbeat[2];

wire [2:0] wg_end = (layer_id == L0) ? 3'd2 :
                    (layer_id == L1) ? 3'd3 :
                    (layer_id == LD) ? 3'd4 : 3'd0;

wire wg_at_end  = (wg == wg_end);
wire row_at_end = (row == 8'd63);                                // chi y nghia o L0
wire filter_done_l0 = (layer_id == L0) & wg_at_end & row_at_end; // L0: xong 1 filter
wire e_at_end = (layer_id == L0) ? (e == 3'd3) :
                (layer_id == LD) ? (e == 3'd1) : (e == 3'd7);
wire layer_done = wg_at_end & e_at_end & ((layer_id != L0) | row_at_end);

// (so lan valid_PE_array = 1 cua 1 luot quet) - 1
reg [DATA_WIDTH-1:0] n_sweep_m1;
always @(*) begin
    case (layer_id)
        L0:      n_sweep_m1 = 16'd239;     // 240 window / hang
        L1:      n_sweep_m1 = 16'd239;
        L21:     n_sweep_m1 = 16'd79;
        L22:     n_sweep_m1 = 16'd79;
        LD:      n_sweep_m1 = 16'd0;       // Dense
        default: n_sweep_m1 = 16'd0;      
    endcase
end

wire [WADDR_WIDTH-1:0] e_w    = {{(WADDR_WIDTH-3){1'b0}}, e};
wire [WADDR_WIDTH-1:0] wg_w   = {{(WADDR_WIDTH-3){1'b0}}, wg};
wire [WADDR_WIDTH-1:0] beat_w = {{(WADDR_WIDTH-2){1'b0}}, wbeat[1:0]};

reg [WADDR_WIDTH-1:0] w_base;      // tu dau tien cua layer trong file .mem
reg [WADDR_WIDTH-1:0] w_grp;       // chi so nhom = e * so_nhom + wg
always @(*) begin
    case (layer_id)
        L0: begin
            w_base = 9'd0;
            w_grp  = e_w + (e_w << 1) + wg_w;           // địa chỉ base của wg: filter * 3 + wg
            // Filter1:(wg3, wg2, wg1) -- Filter2:(wg3, wg2, wg1) -- Filter3:(wg3, wg2, wg1)
            // Mà mỗi wg là 16 weight <=> 4 ô nhớ địa chỉ <=> 4 beat nạp
            // => Filter 1 lưu vào địa chỉ 0, 1, 2, ..., 11; 
            // => Filter 2 lưu vào địa chỉ 12, 13, 14, ..., 23;
        end
        L1: begin
            w_base = 9'd48;
            w_grp  = (e_w << 2) + wg_w;                 
        end
        L21: begin
            w_base = 9'd176;
            w_grp  = e_w;                               // 1 nhom / filter
        end
        L22: begin
            w_base = 9'd208;
            w_grp  = e_w;
        end
        LD: begin
            w_base = 9'd240;
            w_grp  = e_w + (e_w << 2) + wg_w;
        end
        default: begin                                  
            w_base = 0;
            w_grp  = 0;      
        end
    endcase
end

assign weight_addr = w_base + (w_grp << 2) + beat_w;

//==================================================================
// FSM: thanh ghi trang thai
//==================================================================
always @(posedge clk or negedge rst_n) begin
    if (~rst_n) state <= S_IDLE;
    else        state <= next_state;
end

// FSM: trang thai ke tiep
always @(*) begin
    next_state = state;
    case (state)
        S_IDLE:        if (start) next_state = S_LOAD_INPUT;
        S_LOAD_INPUT:  if (full_write_pixel) next_state = S_LAYER_INIT;
        S_LAYER_INIT:  next_state = S_LAYER_START;              // S_LAYER_START: reset phan pooling + bo dia chi ghi
        S_LAYER_START: next_state = S_SETUP;                    // S_SETUP: chi la state cho.
        S_SETUP:       next_state = S_ZERO_PE;
        S_ZERO_PE:     next_state = S_WEIGHT;
        S_WEIGHT:      if (full_weight) next_state = S_START;   // S_START: bat start_section de doc pixel vao
        S_START:       next_state = S_READ;                     // S_READ: vua doc pixel vao, vua dem valid_PE_array
        S_READ:        if (valid_PE_array && (cnt_valid == n_sweep_m1)) next_state = S_NEXT;
        S_NEXT:        next_state = layer_done     ? S_LAYER_END  :
                                    filter_done_l0 ? S_END_FILTER_L0 : S_SETUP;
        S_END_FILTER_L0:  if (done_write) next_state = S_LAYER_START;   // filter ke: start_layer moi (w_start_idx = e*15360)
        S_LAYER_END:   if (done_write) next_state = (layer_id == LD) ? S_PREDICT : S_LAYER_INIT;
        S_PREDICT:     next_state = S_PREDICT;      // giu den khi reset
        default:       next_state = S_IDLE;
    endcase
end

//==================================================================
// Bo dem beat doc weight: =0 ngoai S_WEIGHT, tang den 4 trong S_WEIGHT roi dung
//==================================================================
always @(posedge clk or negedge rst_n) begin
    if (~rst_n)
        wbeat <= 3'd0;
    else if (state != S_WEIGHT)
        wbeat <= 3'd0;
    else if (~wbeat[2])
        wbeat <= wbeat + 3'd1;
end

//==================================================================
// Bo dem layer / filter / hang / nhom / valid
//==================================================================
always @(posedge clk or negedge rst_n) begin
    if (~rst_n) begin
        layer_id  <= 3'd0;
        e         <= 3'd0;
        wg        <= 3'd0;
        row       <= 8'd0;
        cnt_valid <= 16'd0;
        base_c    <= 0;
        row_base  <= 0;
    end
    else begin
        case (state)
            S_LAYER_INIT: begin
                e        <= 3'd0;
                wg       <= 3'd0;
                row      <= 8'd0;
                base_c   <= 0;
                row_base <= 0;
            end

            S_START: cnt_valid <= 16'd0;

            S_READ: if (valid_PE_array) cnt_valid <= cnt_valid + 16'd1;

            S_NEXT: begin
                if (~wg_at_end)
                    wg <= wg + 3'd1;
                else begin                                      // da xong nhom weight cuoi (L0, L1, Dense co nhieu nhom)
                    wg <= 3'd0;
                    case (layer_id)
                        L0: begin
                            if (row_at_end) begin               // het 64 hang -> sang filter ke
                                row      <= 8'd0;
                                row_base <= 0;
                                e        <= e + 3'd1;
                                base_c   <= base_c + 15360;     // w_start_idx cua filter ke
                            end
                            else begin
                                row      <= row + 8'd1;
                                row_base <= row_base + 240;     // sang hang ke
                            end
                        end
                        L1: begin
                            e <= e + 3'd1;
                            if (e[0]) base_c <= base_c + 15360;   // sang ma tran c ke tiep
                        end
                        default: e <= e + 3'd1;
                    endcase
                end
            end

            S_LAYER_END: if (done_write && layer_id != LD) layer_id <= layer_id + 3'd1;

            default: ;
        endcase
    end
end

//==================================================================
// Giai ma tham so layer + tham so luot quet (to hop)
//==================================================================
wire signed [IDX_WIDTH-1:0] e_s  = {{(IDX_WIDTH-3){1'b0}}, e};
wire signed [IDX_WIDTH-1:0] wg16 = {{(IDX_WIDTH-7){1'b0}}, wg, 4'b0000};      // wg << 4
wire signed [IDX_WIDTH-1:0] e80  = (e_s <<< 6) + (e_s <<< 4);                // e * 80 (dich + cong)

always @(*) begin
    ram_sel        = 1'b0;
    dense_layer    = 1'b0;
    w_start_idx    = 0;
    w_step_in      = 0;
    w_len_in       = 16'd1;
    w_step_out     = 0;
    w_total        = 16'd0;
    start_read_addr = 0;
    offset         = 10'sd0;
    moving         = 16'd1;
    num_col        = 0;
    Padding_EN     = 1'b0;
    col_start      = 0;
    col_step       = 10'sd0;
    mode           = 1'b0;
    first_group    = 1'b1;
    last_group     = 1'b1;
    EN_Relu        = 1'b0;
    mode_ReLU      = 2'd3;
    EN_avgpool     = 1'b0;
    pool_sel       = 1'b0;

    case (layer_id)
        //---------------- Layer 0: Conv2D 4 x (1,40), padding same
        // Sliding window theo HANG: 1 luot = 1 hang x 1 nhom 16 tap, 240 window.
        // 1 window / chu ky, can 15 pixel dau de do day reg_pixel -> moving = 240 + 15 = 255.
        // Pixel_Counter dung doc dung sau 255 pass nen khong co window thua.
        // Cot pixel dau tien = 16*wg - 19 -> window dau tien (sau 16 pixel) ung voi cot output j = 0.
        L0: begin
            mode           = 1'b1;
            ram_sel        = 1'b0;
            offset         = 10'sd1;
            moving         = 16'd255;
            Padding_EN     = 1'b1;
            num_col        = 240;
            start_read_addr= row_base - 19 + wg16;           // idx phang = row*240 + (16wg - 19), co the am / lan sang hang khac -> mask boi padding
            col_start      = wg16 - 19;
            col_step       = 10'sd1;
            first_group    = (wg == 3'd0);
            last_group     = (wg == 3'd2);
            EN_Relu        = 1'b1;
            mode_ReLU      = 2'd0;                 // 0.6 Q8.8
            EN_avgpool     = 1'b0;
            // ghi RAM_1: idx = e*15360 + j*64 + r  (j: cot, r: hang)
            w_start_idx    = base_c;               // e*15360 (start_layer moi filter)
            w_step_in      = 64;                   // j -> j+1
            w_len_in       = 16'd240;              // 240 cot / hang
            w_step_out     = 1;                    // r -> r+1
            w_total        = 16'd15360;            // 1 filter / start_layer
        end

        //---------------- Layer 1: DepthConv2D 8 x (64,1) + AvgPool (1,3)
        L1: begin
            mode           = 1'b0;
            ram_sel        = 1'b1;
            offset         = 10'sd64;
            moving         = 16'd240;
            Padding_EN     = 1'b0;
            start_read_addr = base_c + wg16;             // c*15360 + 16g
            first_group    = (wg == 3'd0);
            last_group     = (wg == 3'd3);
            EN_Relu        = 1'b1;
            mode_ReLU      = 2'd1;                 // 0.5 Q8.8
            EN_avgpool     = 1'b1;
            pool_sel       = 1'b0;                     // chia 3
            w_start_idx    = 0;
            w_step_in      = 1;
            w_len_in       = 16'd80;
            w_step_out     = 80;
            w_total        = 16'd640;
        end

        //---------------- Layer 2.1: DepthConv2D 8 x (1,16), padding same
        L21: begin
            mode           = 1'b0;                     // dùng được mode 1: mode = 1'b1
            ram_sel        = 1'b0;
            offset         = 10'sd1;            
            moving         = 16'd80;                   // khi dùng mode 1 => moving = 95
            Padding_EN     = 1'b1;
            num_col        = 80;
            start_read_addr = e80 - 7;                  // e*80 - 7
            col_start      = -7;
            col_step       = 10'sd1;
            first_group    = 1'b1;
            last_group     = 1'b1;
            EN_Relu        = 1'b0;
            EN_avgpool     = 1'b0;
            w_start_idx    = 0;
            w_step_in      = 8;
            w_len_in       = 16'd80;
            w_step_out     = 1;
            w_total        = 16'd640;
        end

        //---------------- Layer 2.2: Pointwise 1x1 + LeakyReLU + AvgPool (1,8)
        L22: begin
            mode           = 1'b0;
            ram_sel        = 1'b1;
            offset         = 10'sd8;
            moving         = 16'd80;
            Padding_EN     = 1'b0;
            start_read_addr = 0;
            first_group    = 1'b1;
            last_group     = 1'b1;
            EN_Relu        = 1'b1;
            mode_ReLU      = 2'd2;                 // 0.4 Q8.8
            EN_avgpool     = 1'b1;
            pool_sel       = 1'b1;                     // chia 8
            w_start_idx    = 0;
            w_step_in      = 8;
            w_len_in       = 16'd10;
            w_step_out     = 1;
            w_total        = 16'd80;
        end

        //---------------- Dense 80 -> 2
        default: begin
            mode           = 1'b0;
            ram_sel        = 1'b0;
            dense_layer    = 1'b1;
            offset         = 10'sd0;                   // khong dung (moving = 1)
            moving         = 16'd1;
            Padding_EN     = 1'b0;
            start_read_addr = wg16;                      // 16g
            first_group    = (wg == 3'd0);
            last_group     = (wg == 3'd4);
            EN_Relu        = 1'b0;
            EN_avgpool     = 1'b0;
            w_total        = 16'd2;
        end
    endcase
end

endmodule