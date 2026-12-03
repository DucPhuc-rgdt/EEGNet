`timescale 1ns / 1ps

// =====================================================================
// Testbench top_design (EEGNet) - chay nhieu anh lien tiep (NUM_TEST <= 20)
//
//  File du lieu (moi loai dung 1 file):
//   - INPUT_FILE : cac anh ghep lien tiep, moi dong 1 pixel Q8.8 (hex 16 bit).
//                  Anh t chiem dong [t*15360 .. t*15360+15359].
//   - WEIGHT_FILE: 280 tu 64 bit (hex), 4 weight / tu.
//   - LABEL_FILE : NUM_TEST dong, moi dong 1 chu so hex 0/1 (label tham chieu).
//
//  Luong chay:
//   1. Reset dau -> DUT o S_IDLE -> nap 280 tu weight qua PIO (1 lan duy nhat).
//   2. Moi test: xung rst_n (weight RAM khong bi xoa) -> start -> nap 15360 pixel
//      -> cho done_valid -> in so chu ky tung layer, result_sf0/1, label.
//   3. Cuoi: in bang tong hop.
//
//  Luu y: layer 0 co 4 xung start_layer (moi filter 1 xung) -> chi lay xung
//  DAU TIEN cua moi layer lam moc bat dau layer.
//  Cac phep * va / chi dung trong testbench (tinh dia chi file, hien thi).
// =====================================================================
module top_design_multi_tb;

// ---------------- Tham so
parameter NUM_TEST    = 445;                        
parameter INPUT_FILE  = "Input_EEGNet_Q88_total.mem";
parameter WEIGHT_FILE = "weight_EEGNet_Q88.mem";
parameter LABEL_FILE  = "Label_EEGNet_total.mem";

localparam MAX_TEST           = 945;
localparam CLK_PERIOD         = 10;                  // ns
localparam NUM_PIXEL          = 15360;               // 64 x 240
localparam NUM_WORD           = 280;
localparam NUM_LAYER          = 5;                   // L0, L1, L2.1, L2.2, Dense
localparam MAX_CYCLE_PER_TEST = 5000000;
localparam [3:0] S_IDLE       = 4'd0;

// ---------------- Tin hieu
reg         clk = 0;
reg         rst_n = 0;
reg         start = 0;
reg         wr_en_input = 0;
reg  [15:0] data_in_pixel = 0;
reg         wr_en_weight = 0;
reg  [8:0]  load_weight_addr = 0;
reg  [63:0] data_in_weight = 0;

wire        full_write_pixel;
wire        label;
wire        done_valid;
wire [15:0] result_sf0;
wire [15:0] result_sf1;
wire [3:0]  cur_state;

// ---------------- Bo nho
reg [15:0] input_mem  [0:MAX_TEST*NUM_PIXEL-1];
reg [63:0] weight_mem [0:NUM_WORD-1];
reg [3:0]  label_mem  [0:MAX_TEST-1];

// ---------------- Ket qua tung test
reg signed [15:0] res_sf0 [0:MAX_TEST-1];
reg signed [15:0] res_sf1 [0:MAX_TEST-1];
reg               res_lbl [0:MAX_TEST-1];
integer           res_cyc [0:MAX_TEST-1];   // tong chu ky (co nap anh)

// ---------------- DUT
top_design dut (
    .clk(clk), .rst_n(rst_n), .start(start),
    .wr_en_input(wr_en_input), .data_in_pixel(data_in_pixel), .full_write_pixel(full_write_pixel),
    .wr_en_weight(wr_en_weight), .load_weight_addr(load_weight_addr), .data_in_weight(data_in_weight),
    .label(label), .done_valid(done_valid), .result_sf0(result_sf0), .result_sf1(result_sf1),
    .cur_state(cur_state)
);

// ---------------- Clock
always #(CLK_PERIOD/2) clk = ~clk;

// ---------------- Dem chu ky + moc bat dau moi layer (xung start_layer DAU TIEN)
integer cycle = 0;
integer cyc_start = 0;
integer cyc_end   = 0;
integer cyc_layer_start [0:NUM_LAYER-1];
reg     layer_seen      [0:NUM_LAYER-1];

always @(posedge clk) cycle = cycle + 1;

always @(posedge clk) begin
    if (dut.start_layer && !layer_seen[dut.controller_inst.layer_id]) begin
        layer_seen[dut.controller_inst.layer_id]      = 1'b1;
        cyc_layer_start[dut.controller_inst.layer_id] = cycle;
    end
end

// ---------------- Bien dieu khien
integer t, i, n;
integer cur_t = 0;          // test dang chay (cho timeout)
integer n_pass, n_err;
integer weight_mismatch;
reg     ref_lbl;
reg     ref_ok;

// =====================================================================
// Kich ban chinh
// =====================================================================
initial begin
    for (i = 0; i < NUM_LAYER; i = i + 1) begin
        cyc_layer_start[i] = 0;
        layer_seen[i]      = 1'b0;
    end

    if (NUM_TEST < 1 || NUM_TEST > MAX_TEST) begin
        $display("LOI: NUM_TEST = %0d khong hop le (phai 1..%0d)", NUM_TEST, MAX_TEST);
        $finish;
    end
    else begin
        // ---------------- Doc file
        $readmemh(INPUT_FILE,  input_mem, 0, NUM_TEST*NUM_PIXEL-1);
        $readmemh(WEIGHT_FILE, weight_mem);
        $readmemh(LABEL_FILE,  label_mem, 0, NUM_TEST-1);

        if ((^input_mem[NUM_TEST*NUM_PIXEL-1]) === 1'bx)
            $display("CANH BAO: %s co it hon %0d pixel (pixel cuoi la X)", INPUT_FILE, NUM_TEST*NUM_PIXEL);
        if ((^weight_mem[NUM_WORD-1]) === 1'bx)
            $display("CANH BAO: %s co it hon %0d tu (tu cuoi la X)", WEIGHT_FILE, NUM_WORD);
        if ((^label_mem[NUM_TEST-1]) === 1'bx)
            $display("CANH BAO: %s co it hon %0d dong label", LABEL_FILE, NUM_TEST);

        // ---------------- Reset dau
        rst_n = 0;
        repeat (5) @(negedge clk);
        rst_n = 1;
        repeat (2) @(negedge clk);

        // ---------------- Nap weight 1 lan (DUT dang o S_IDLE)
        if (cur_state !== S_IDLE)
            $display("LOI: cur_state = %0d, DUT khong o S_IDLE khi nap weight", cur_state);

        for (i = 0; i < NUM_WORD; i = i + 1) begin
            wr_en_weight     = 1;
            load_weight_addr = i;
            data_in_weight   = weight_mem[i];
            @(negedge clk);
        end
        wr_en_weight = 0;
        repeat (2) @(negedge clk);

        // kiem tra weight RAM (hierarchical, chi dung khi mo phong)
        weight_mismatch = 0;
        for (i = 0; i < NUM_WORD; i = i + 1)
            if (dut.weight_ram_inst.mem[i] !== weight_mem[i]) begin
                weight_mismatch = weight_mismatch + 1;
                if (weight_mismatch <= 5)
                    $display("LOI weight RAM [%0d]: RAM = %h, file = %h", i, dut.weight_ram_inst.mem[i], weight_mem[i]);
            end
        if (weight_mismatch == 0) $display("Nap weight xong: %0d tu, kiem tra RAM OK", NUM_WORD);
        else                      $display("Nap weight: %0d tu SAI", weight_mismatch);

        // ---------------- Cac test
        for (t = 0; t < NUM_TEST; t = t + 1) begin
            cur_t = t;

            // xung rst_n (weight RAM khong bi xoa)
            start       = 0;
            wr_en_input = 0;
            rst_n       = 0;
            repeat (5) @(negedge clk);
            rst_n = 1;
            repeat (2) @(negedge clk);

            for (i = 0; i < NUM_LAYER; i = i + 1) begin
                cyc_layer_start[i] = 0;
                layer_seen[i]      = 1'b0;
            end

            // xung start
            start     = 1;
            cyc_start = cycle;
            @(negedge clk);
            start = 0;

            // nap anh t
            for (n = 0; n < NUM_PIXEL; n = n + 1) begin
                wr_en_input   = 1;
                data_in_pixel = input_mem[t*NUM_PIXEL + n];
                @(negedge clk);
            end
            wr_en_input = 0;

            // cho ket qua
            wait (done_valid);
            cyc_end = cycle;
            @(negedge clk);

            res_sf0[t] = result_sf0;
            res_sf1[t] = result_sf1;
            res_lbl[t] = label;
            res_cyc[t] = cyc_end - cyc_start;

            // ---------------- In ket qua test t
            $display("==================================================");
            $display("TEST %0d / %0d", t, NUM_TEST-1);

            if (t <= 5) begin
                $display("  So chu ky tung layer:");
                for (i = 0; i < NUM_LAYER; i = i + 1) begin
                    if (i < NUM_LAYER-1) $display("    Layer %0d : %0d chu ky", i, cyc_layer_start[i+1] - cyc_layer_start[i]);
                    else                 $display("    Layer %0d : %0d chu ky", i, cyc_end - cyc_layer_start[i]);
                end
                $display("    Nap anh                    : %0d chu ky", cyc_layer_start[0] - cyc_start);
                $display("    Toan model (khong nap anh) : %0d chu ky", cyc_end - cyc_layer_start[0]);
                $display("    Toan model (co nap anh)    : %0d chu ky", cyc_end - cyc_start);

                $display("  result_sf0 = %0d (Q8.8 = %f)", $signed(result_sf0), $signed(result_sf0) / 256.0);
                $display("  result_sf1 = %0d (Q8.8 = %f)", $signed(result_sf1), $signed(result_sf1) / 256.0);
                $display("  label DUT  = %0d", label);
            end
            
            
        end

        // ---------------- Bang tong hop
        n_pass = 0;
        n_err  = 0;
        $display("");
        $display("==================================================================================");
        $display("BANG TONG HOP (%0d test)", NUM_TEST);
        $display("Test |  result_sf0 |  result_sf1 | label DUT | label ref | Ket qua | Chu ky (co nap anh)");
        $display("----------------------------------------------------------------------------------");
        for (t = 0; t < NUM_TEST; t = t + 1) begin
            ref_ok  = ~((^label_mem[t]) === 1'bx);
            ref_lbl = label_mem[t][0];
            if (!ref_ok) begin
                n_err = n_err + 1;
                $display("%4d | %11d | %11d | %9d |     N/A   |   N/A   | %0d",
                         t, res_sf0[t], res_sf1[t], res_lbl[t], res_cyc[t]);
            end
            else if (res_lbl[t] === ref_lbl) begin
                n_pass = n_pass + 1;
                $display("%4d | %11d | %11d | %9d | %9d |  PASS   | %0d",
                         t, res_sf0[t], res_sf1[t], res_lbl[t], ref_lbl, res_cyc[t]);
            end
            else begin
                n_err = n_err + 1;
                $display("%4d | %11d | %11d | %9d | %9d |  FAIL   | %0d",
                         t, res_sf0[t], res_sf1[t], res_lbl[t], ref_lbl, res_cyc[t]);
            end
        end
        $display("----------------------------------------------------------------------------------");
        $display("Dung: %0d / %0d  (do chinh xac = %f %%)", n_pass, NUM_TEST, n_pass * 100.0 / NUM_TEST);
        if (n_err != 0) $display("Sai / khong co label ref: %0d", n_err);
        $display("==================================================================================");
        $finish;
    end
end

// ---------------- Timeout (nhan theo NUM_TEST)
initial begin
    if (NUM_TEST >= 1 && NUM_TEST <= MAX_TEST) begin
        repeat (NUM_TEST) #(CLK_PERIOD * MAX_CYCLE_PER_TEST);   // 50.000.000 ns / lan, khong tran
        $display("TIMEOUT: qua %0d chu ky (%0d test) ma chua xong. Dang chay test %0d, state = %0d, layer = %0d",
                 64'd1 * MAX_CYCLE_PER_TEST * NUM_TEST, NUM_TEST, cur_t,
                 dut.controller_inst.state, dut.controller_inst.layer_id);
        $finish;
    end
end

endmodule
