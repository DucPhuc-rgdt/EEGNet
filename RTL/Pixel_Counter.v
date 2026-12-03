module Pixel_Counter #(
    parameter DATA_WIDTH = 16,
    parameter SIZE = 61440                 
)(
    input  wire                          clk,
    input  wire                          rst_n,

    input  wire signed [$clog2(SIZE):0]  start_read_addr,   // addr tuyet doi bat dau window, KHONG can chia het 4, CO THE AM (padding trai)
    input  wire signed [9:0]             offset,           // buoc nhay idx tuyet doi giua 2 luot lien tiep, max: +240
    input  wire [DATA_WIDTH-1:0]         moving,           // tong so luot
    input  wire signed [$clog2(SIZE):0]  num_col,          // so cot cua 1 hang; cot >= num_col -> padding PHAI = 0 (chi tac dung khi Padding_EN = 1)
    input  wire                          Padding_EN,       // 1: padding trai/phai cua anh (cot<0, cot>=num_col); 0: tat (num_col khong duoc dung)
    input  wire signed [$clog2(SIZE):0]  col_start,        // cot cua pixel dau tien o pass 0 (CO THE AM); chi dung de mask padding, khong anh huong dia chi
    input  wire signed [9:0]             col_step,         // do tang cot sau moi pass (Layer 0: 0, Layer 2.1: 1)

    input  wire                          mode,
    input  wire                          r_en,
    input  wire                          start_section,    // khi cần đọc window mới ở chỉ số first khác.

    input  wire                          w_en,
    input  wire [$clog2(SIZE):0]         write_idx,

    
    //debug
    // output wire [DATA_WIDTH-1:0]         completed_pixel,
    // output wire [$clog2(SIZE):0]         pass_index,

    output reg                           all_done,    
    output reg  [3:0]                    padding_pos,  // padding theo VI TRI k=0..3 trong window 
    output reg  [1:0]                    r_shift_out,  // = addr_start[1:0]

    output reg [$clog2(SIZE>>2)-1:0]    addr_r_A, addr_r_B, addr_r_C, addr_r_D,
    output reg [$clog2(SIZE>>2)-1:0]    addr_w,         // 4 bank chung 1 addr_w
    output reg                          w_en_A, w_en_B, w_en_C, w_en_D,
    output reg                          r_en_A, r_en_B, r_en_C, r_en_D
);

localparam READ_SIZE_WIDTH = 6;
localparam BANK_ADDR = $clog2(SIZE>>2);
localparam IDX_WIDTH = $clog2(SIZE) + 1;   // thêm bit để biểu diễn idx âm
localparam NUM_PE    = 16;

wire [1:0] write_sel;
assign write_sel = write_idx[1:0];

reg signed [IDX_WIDTH-1:0] pass_idx;
reg signed [IDX_WIDTH-1:0] addr_start;
reg signed [IDX_WIDTH-1:0] col_cur;      // cot cua pixel dau tien o pass hien tai (dung mask padding)

reg [DATA_WIDTH-1:0] completed_read_pixel;   // so pixel da tieu thu (ke ca padding) trong luot hien tai

wire [1:0]                  r_shift = addr_start[1:0];      
wire signed [BANK_ADDR-1:0] addr_base = addr_start >>> 2;
wire [DATA_WIDTH-1:0]       quad_cnt  = completed_read_pixel >> 2;

wire [BANK_ADDR-1:0] addr_common = addr_base + quad_cnt[BANK_ADDR-1:0];

wire read_ena;
assign read_ena = (r_en & ~start_section & ~all_done);

wire signed [IDX_WIDTH-1:0] rel_col0 = col_cur + $signed({1'b0, completed_read_pixel});

always @(posedge clk or negedge rst_n) begin
    if (~rst_n) begin
        r_en_A <= 0;
        r_en_B <= 0;
        r_en_C <= 0;
        r_en_D <= 0;

        w_en_A <= 0;
        w_en_B <= 0;
        w_en_C <= 0;
        w_en_D <= 0;
    end 
    else begin
        w_en_A <= w_en && (write_sel == 2'b00);
        w_en_B <= w_en && (write_sel == 2'b01);
        w_en_C <= w_en && (write_sel == 2'b10);
        w_en_D <= w_en && (write_sel == 2'b11);
        addr_w <= write_idx >> 2;

        r_en_A <= read_ena;
        r_en_B <= read_ena;
        r_en_C <= read_ena;
        r_en_D <= read_ena;
        addr_r_A <= addr_common + ((0 < r_shift) ? 1'b1 : 1'b0);
        addr_r_B <= addr_common + ((1 < r_shift) ? 1'b1 : 1'b0);
        addr_r_C <= addr_common + ((2 < r_shift) ? 1'b1 : 1'b0);
        addr_r_D <= addr_common + ((3 < r_shift) ? 1'b1 : 1'b0);

    end
end

always @(posedge clk or negedge rst_n) begin
    if (~rst_n) begin
        pass_idx             <= 0;
        addr_start           <= 0;
        col_cur              <= 0;
        completed_read_pixel <= 0;
        padding_pos          <= 4'b0000;
        r_shift_out          <= 2'b00;
        all_done             <= 0;
    end
    else if (start_section) begin
        pass_idx             <= 0;
        addr_start           <= start_read_addr;
        col_cur              <= col_start;
        completed_read_pixel <= 0;
        padding_pos          <= 4'b0000;
        r_shift_out          <= 2'b00;
        all_done             <= 0;
    end
    else begin
        
        r_shift_out <= r_shift;
        padding_pos[(r_shift + 0) & 2'b11] <= (Padding_EN && ((rel_col0 < 0)     || (rel_col0 >= num_col)));
        padding_pos[(r_shift + 1) & 2'b11] <= (Padding_EN && ((rel_col0 + 1 < 0) || (rel_col0 + 1 >= num_col)));
        padding_pos[(r_shift + 2) & 2'b11] <= (Padding_EN && ((rel_col0 + 2 < 0) || (rel_col0 + 2 >= num_col)));
        padding_pos[(r_shift + 3) & 2'b11] <= (Padding_EN && ((rel_col0 + 3 < 0) || (rel_col0 + 3 >= num_col)));
        
        if (mode == 1'b0) begin 
            if (completed_read_pixel == NUM_PE-4) begin
                if (pass_idx == moving-1)
                    all_done <= 1'b1;
                else begin
                    pass_idx      <= pass_idx + 1'b1;
                    addr_start    <= addr_start + offset;
                    col_cur       <= col_cur + col_step;
                    completed_read_pixel <= 0;
                end
            end
            else begin
                if (r_en) begin
                    completed_read_pixel <= start_section ? 0 : (completed_read_pixel + 4);
                end
            end
        end
        else if (mode == 1'b1 & r_en) begin
            if (pass_idx == moving-1)
                all_done <= 1'b1;
            else begin
                pass_idx      <= pass_idx + 1'b1;
                addr_start    <= addr_start + offset;
                col_cur       <= col_cur + col_step;
                completed_read_pixel <= 0;
            end
        end
    end
end

// //debug
// assign completed_pixel = completed_read_pixel;
// assign pass_index = pass_idx;

endmodule

/*
- 1 lượt đọc 16 pixel là 1 pass.
- chỉ read mới cần start_section, write thì ngay lập tức.

- cách điều khiển:
+ Write: bật w_en và write_idx --> ngay chu kỳ sau sẽ phát ra tín hiệu điều khiển theo bank
+ Read:
    * bắt đầu: bật start_section
    * r_en = 1
    * start_read_addr -> chỉ số bắt đầu (qui đổi từ bank: start_read_addr = bank_idx * 4 + bank_sel)
    * số pixel cần đọc: 16 = số PE, hoặc nhỏ hơn
    * offset: bước nhảy sau mỗi NUM_PE pixel
    * moving: số lần nhảy

    * với mỗi addr_start -> 4 chu kỳ đọc 16 pixel liên tiếp tính từ addr_start
    sau đó (addr_start = addr_start + offset) -> 4 chu kỳ đọc 16 pixel liên tiếp từ addr_start
    => mode 1 bỏ đi việc chờ 4 chu kỳ.
*/