`timescale 1ns / 1ps

// - Input : 1 mau / chu ky valid_in (RAM chi xuat 1 pixel moi lan).
//           N mau valid LIEN TIEP nhau .
// - Output: 1 ket qua / N mau, valid_out = 1 trong 1 chu ky.
// - EN_avgpool = 0 -> bypass: data_in/valid_in di qua chuoi delay 3 tang (cung latency).
// - Latency: 3 chu ky (tinh tu canh clock lay mau cuoi cua window den canh clock
//   valid_out len 1 nhu thanh ghi).
// - Module chạy pipeline, nên window sau có thể vào ngay chu kỳ kế tiếp sau mẫu cuối của window trước, 
//   không cần chờ kết quả window trước ra.
// - Cách chia 3: 1/3 xấp xỉ giá trị 0x555555/2^24 => Nhân với giá trị này
//                (sẽ nhân 0x55 trước rồi nhân 0x10101 sau) -> cuối cùng dịch 24 bit
// - Cách chia 8: cộng offset 3 hoặc 4 (tùy dấu) trước khi shift 3 bit.

module AvgPool #(
    parameter DATA_WIDTH = 16
)(
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          set_to_zero,   
    input  wire                          EN_avgpool,    // 1: pooling, 0: bypass
    input  wire                          pool_sel,      // 0: chia 3, 1: chia 8

    input  wire                          valid_in,
    input  wire signed [DATA_WIDTH-1:0]  data_in,

    output reg                           valid_out,
    output reg  signed [DATA_WIDTH-1:0]  data_out
);

    localparam SUM_WIDTH = DATA_WIDTH + 3;   // tong toi da 8 mau
    localparam MID_WIDTH = SUM_WIDTH + 7;    // sum * 0x55 (< 2^7)
    localparam RND_WIDTH = MID_WIDTH + 17;   // sum * 0x555555

    //cộng dồn N mẫu
    reg [2:0] cnt;
    reg signed [SUM_WIDTH-1:0] acc;

    wire [2:0] last_idx = pool_sel ? 4'd7 : 4'd2;
    wire       take     = valid_in & EN_avgpool;
    wire       last     = take & (cnt == last_idx);

    wire signed [SUM_WIDTH-1:0] x_ext    = data_in;     
    wire signed [SUM_WIDTH-1:0] acc_next = (cnt == 3'd0) ? x_ext : (acc + x_ext);

    //==================================================================
    // Tang 1: chot tong  |  Tang 2: tinh /8 (cong offset) hoac sum*0x55 (/3)
    // Tang 3: dich/lam tron ra data_out
    //==================================================================
    reg signed [SUM_WIDTH-1:0] sum_reg;
    wire sign_sum = sum_reg[SUM_WIDTH-1];
    reg valid1, valid2;

    wire signed [MID_WIDTH-1:0] sum_ext  = sum_reg;               
    wire signed [MID_WIDTH-1:0] off8     = sign_sum ? 3 : 4;
    wire signed [MID_WIDTH-1:0] mid_next = pool_sel ? (sum_ext + off8) : (sum_ext + (sum_ext <<< 2) + (sum_ext <<< 4) + (sum_ext <<< 6));
    // đây là các bước chuẩn bị để chia 3 hoặc 8 (phục vị việc làm tròn). 
    // Chia 8 thì cộng 3 hoặc 4 tùy dấu
    // Chia 3 thì nhân với 0x55 -> để chuẩn bị nhân 0x10101 sau.

    reg signed [MID_WIDTH-1:0] mid_reg;
    reg                        sign_r;

    // chia 3: mid_reg * 0x10101 = sum * 0x555555
    wire signed [RND_WIDTH-1:0] m_ext   = {{(RND_WIDTH-MID_WIDTH){mid_reg[MID_WIDTH-1]}}, mid_reg};
    wire signed [RND_WIDTH-1:0] off3 = sign_r ? ((1 << 23) - 1) : (1 << 23);   // lưu ý: đây là số dương.
    wire signed [RND_WIDTH-1:0] p_round = m_ext + (m_ext <<< 8) + (m_ext <<< 16) + off3;  // thực hiện chia 3: sum * 0x555555 + offset làm tròn
    wire signed [RND_WIDTH-1:0] p_shift = p_round >>> 24;             // bước cuối của phép làm tròn.

    // chia 8
    wire signed [MID_WIDTH-1:0] d8 = mid_reg >>> 3;

    wire signed [DATA_WIDTH-1:0] result = pool_sel ? d8[DATA_WIDTH-1:0] : p_shift[DATA_WIDTH-1:0];

    reg                          byp_valid;
    reg signed [DATA_WIDTH-1:0]  byp_data;

    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            cnt        <= 0;
            acc        <= 0;
            sum_reg    <= 0;
            valid1     <= 0;
            mid_reg    <= 0;
            sign_r     <= 0;
            valid2     <= 0;
            byp_valid  <= 0;
            byp_data   <= 0;
            valid_out  <= 0;
            data_out   <= 0;
        end
        else if (set_to_zero) begin
            cnt        <= 0;
            acc        <= 0;
            sum_reg    <= 0;
            valid1     <= 0;
            mid_reg    <= 0;
            sign_r     <= 0;
            valid2     <= 0;
            byp_valid  <= 0;
            byp_data   <= 0;
            valid_out  <= 0;
            data_out   <= 0;
        end
        else begin
            // ---- tang 0 -> 1
            if (take) begin
                acc <= acc_next;
                cnt <= last ? 3'd0 : (cnt + 3'd1);
            end
            if (~EN_avgpool) cnt <= 0;
            valid1 <= last;
            if (last) sum_reg <= acc_next;

            // ---- tang 1 -> 2
            mid_reg <= mid_next;
            sign_r  <= sign_sum;
            valid2  <= valid1;

            // ---- bypass: xử lý khi EN_avgpool = 0, 1 chu kỳ cho ổn định.
            byp_valid <= valid_in & ~EN_avgpool;
            byp_data <= data_in;
            
            // ---- tang 2 -> 3 (output)
            if (EN_avgpool) begin
                valid_out <= valid2;
                if (valid2) data_out <= result;
            end
            else begin
                valid_out <= byp_valid;
                if (byp_valid) data_out <= byp_data;
            end
        end
    end

endmodule