/* =====================================================================
 * EEGNet IP - bare-metal test (Vitis, Kria KV260, Cortex-A53)
 *
 * Luong:
 *   A. soft_reset -> nap 280 tu weight qua PIO (1 lan, chi khi IDLE)
 *   B. Moi anh: soft_reset -> start -> DMA 30720 byte -> poll done -> doc ket qua
 *
 * Anh nam san trong DDR tai IMG_BASE (nap bang xsdb: dow -data images.bin 0x10000000).
 * weights.h / labels.h sinh boi mem2bin.py.
 * ===================================================================== */
#include <stdint.h>
#include "xparameters.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xaxidma.h"
#include "xtime_l.h"
#include "sleep.h"

#include "eegnet_regs.h"
#include "weights.h"     
#include "labels.h"      

#ifndef IMG_BASE
#define IMG_BASE        0x10000000UL   /* DDR_LOW, can 64 byte, xa vung chuong trinh */
#endif
#ifndef NUM_IMAGES
#define NUM_IMAGES      945u
#endif
#ifndef PRINT_EACH
#define PRINT_EACH      1              
#endif

#ifndef EEGNET_DMA_BASEADDR
#define EEGNET_DMA_BASEADDR XPAR_AXI_DMA_0_BASEADDR
#endif

#define RESET_WAIT_US       10u
#define TMO_STATE_US        1000u       
#define TMO_DMA_US          100000u     
#define TMO_DONE_US         500000u     

/* Ma loi */
#define E_OK        0
#define E_STATE    -1
#define E_WERR     -2
#define E_DMA      -3
#define E_DONE     -4
#define E_RANGE    -5

static XAxiDma dma;

static u64 now_us(void)   // hàm này trả về thời điểm
{
    XTime t;
    XTime_GetTime(&t);     // đọc giá trị bộ đếm timer, timer đếm từ lúc CPU chạy
    return (u64)t * 1000000ULL / COUNTS_PER_SECOND;
    // COUNTS_PER_SECOND: số nhịp đếm trong 1s (macro trong xtime_l.h)
    // Công thức: (số nhịp đếm được) / (số nhịp trong 1s) --> thời gian
    // nhân 10^6 để đổi sang us
}

static int eegnet_reset_core(void)
{
    EEGNET_WR(EEGNET_REG_CTRL, EEGNET_CTRL_SOFT_RESET);   // soft_reset = 1
    usleep(RESET_WAIT_US);                                // chờ ít nhất (RESET_WAIT_US) us
    EEGNET_WR(EEGNET_REG_CTRL, 0);                         
    usleep(RESET_WAIT_US);

    u64 t0 = now_us();
    while (EEGNET_STATE() != EEGNET_STATE_IDLE) {          // Pooling, reset xong mà quá 1ms chưa về IDLE thì báo lỗi
        if (now_us() - t0 > TMO_STATE_US) return E_STATE;
    }
    return E_OK;
}

static int eegnet_load_weights(void)
{
    int rc = eegnet_reset_core();
    if (rc != E_OK) return rc;

    EEGNET_WR(EEGNET_REG_STATUS, EEGNET_ST_W_ERR);         // xóa W_ERR (giá trị ghi là 1 nhưng ý nghĩa là xóa)

    for (u32 i = 0; i < EEGNET_NUM_WEIGHT_WORDS; i++) {
        uint64_t w = eegnet_weights[i];
        EEGNET_WR(EEGNET_REG_W_ADDR, i);
        EEGNET_WR(EEGNET_REG_W_LO,   (u32)(w & 0xFFFFFFFFu));
        EEGNET_WR(EEGNET_REG_W_HI,   (u32)(w >> 32));      // theo wrap, ghi HI cuối cùng
    }
    if (EEGNET_RD(EEGNET_REG_STATUS) & EEGNET_ST_W_ERR) return E_WERR;
    return E_OK;
}

// chạy 1 test
static int eegnet_run_image(u32 t, int16_t *sf0, int16_t *sf1, u8 *lbl, u32 *dur_us)
{
    const UINTPTR buf = (UINTPTR)IMG_BASE + (UINTPTR)t * EEGNET_IMG_BYTES;
    // UINTPTR là 1 kiểu dữ liệu 64 bit, dùng cho địa chỉ để không bị cắt
    // địa chỉ của input: addr = base + t * 30720

    int rc = eegnet_reset_core();
    if (rc != E_OK) return rc;

    Xil_DCacheFlushRange(buf, EEGNET_IMG_BYTES);
    // đồng bộ dữ liệu giữa (Data Cache của CPU) và (DDR RAM) -> truyền data còn trên cache xuống DDR

    u64 t0 = now_us();

    EEGNET_WR(EEGNET_REG_CTRL, EEGNET_CTRL_START);         // ghi start

    if (XAxiDma_SimpleTransfer(&dma, buf, EEGNET_IMG_BYTES, XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS)
        return E_DMA;
    // XAxiDma_SimpleTransfer: lệnh để lập trình thanh ghi DMA: source addr, length, direct
    // yêu cầu bộ điều khiển AXI DMA thực hiện truyền dữ liệu giữa bộ nhớ DDR RAM và thiết bị ngoại vi

    while (XAxiDma_Busy(&dma, XAXIDMA_DMA_TO_DEVICE)) {
        if (now_us() - t0 > TMO_DMA_US) return E_DMA;
    }

    while (!(EEGNET_RD(EEGNET_REG_STATUS) & EEGNET_ST_DONE)) {
        if (now_us() - t0 > TMO_DONE_US) return E_DONE;
    }
    *dur_us = (u32)(now_us() - t0);

    *sf0 = (int16_t)(EEGNET_RD(EEGNET_REG_RESULT_SF0) & 0xFFFFu);
    *sf1 = (int16_t)(EEGNET_RD(EEGNET_REG_RESULT_SF1) & 0xFFFFu);
    *lbl = (u8)(EEGNET_RD(EEGNET_REG_LABEL) & 1u);
    return E_OK;
}

static void dma_recover(void)
{
    XAxiDma_Reset(&dma);
    u32 n = 100000;
    while (!XAxiDma_ResetIsDone(&dma) && n--) ;
}

/* ---------------- main ---------------- */
static int16_t  res_sf0[NUM_IMAGES];
static int16_t  res_sf1[NUM_IMAGES];

int main(void)
{
    xil_printf("\r\n=== EEGNet IP test (%u anh) ===\r\n", (unsigned)NUM_IMAGES);

    if (NUM_IMAGES > EEGNET_NUM_LABELS) {
        xil_printf("LOI: NUM_IMAGES=%u > so label=%u\r\n", (unsigned)NUM_IMAGES, (unsigned)EEGNET_NUM_LABELS);
        return -1;
    }

    XAxiDma_Config *cfg = XAxiDma_LookupConfigBaseAddr(EEGNET_DMA_BASEADDR);
    if (!cfg || XAxiDma_CfgInitialize(&dma, cfg) != XST_SUCCESS) {
        xil_printf("LOI: khoi tao DMA\r\n");
        return -1;
    }
    
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    // tắt hết interrupt

    /* A. Nap weight */
    int rc = eegnet_load_weights();
    if (rc != E_OK) {
        xil_printf("LOI: nap weight rc=%d (STATUS=0x%08x)\r\n", rc, (unsigned)EEGNET_RD(EEGNET_REG_STATUS));
        return -1;
    }
    xil_printf("Nap weight OK (%u tu)\r\n", (unsigned)EEGNET_NUM_WEIGHT_WORDS);

    /* B. Chay tung anh */
    u32 n_pass = 0, n_fail = 0, n_err = 0;
    u32 sum_us = 0, ok_cnt = 0;

#if PRINT_EACH
    xil_printf("idx,sf0,sf1,label_dut,label_ref,result,us\r\n");
#endif

    for (u32 t = 0; t < NUM_IMAGES; t++) {
        int16_t sf0 = 0, sf1 = 0;
        u8 lbl = 0;
        u32 us = 0;

        rc = eegnet_run_image(t, &sf0, &sf1, &lbl, &us);
        if (rc != E_OK) {
            n_err++;
            xil_printf("%u,ERR,%d,STATUS=0x%08x\r\n", (unsigned)t, rc, (unsigned)EEGNET_RD(EEGNET_REG_STATUS));
            dma_recover();           /* tiep tuc anh sau, khong treo ca chuong trinh */
            continue;
        }

        res_sf0[t] = sf0;
        res_sf1[t] = sf1;
        u8 ref = eegnet_labels[t] & 1u;
        int ok = (lbl == ref);
        if (ok) n_pass++; else n_fail++;
        sum_us += us; ok_cnt++;

#if PRINT_EACH
        xil_printf("%u,%d,%d,%u,%u,%s,%u\r\n", (unsigned)t, (int)sf0, (int)sf1,
                   (unsigned)lbl, (unsigned)ref, ok ? "PASS" : "FAIL", (unsigned)us);
#endif
    }

    u32 total = n_pass + n_fail;
    u32 acc_x10 = total ? (n_pass * 1000u) / total : 0u;
    xil_printf("\r\n=== TONG KET ===\r\n");
    xil_printf("PASS=%u FAIL=%u ERR=%u / %u\r\n", (unsigned)n_pass, (unsigned)n_fail,
               (unsigned)n_err, (unsigned)NUM_IMAGES);
    xil_printf("Do chinh xac = %u.%u %%\r\n", (unsigned)(acc_x10 / 10u), (unsigned)(acc_x10 % 10u));
    if (ok_cnt) xil_printf("Thoi gian TB / anh = %u us\r\n", (unsigned)(sum_us / ok_cnt));
    xil_printf("=== XONG ===\r\n");
    return 0;
}
