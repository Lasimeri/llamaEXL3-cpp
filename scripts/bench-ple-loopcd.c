/*
 * bench-ple-loopcd.c -- Zero-Python deterministic 6-task ablation harness for
 * Qwen4-35B-A3B EXL3-4bpw T=4 Adaptive PLE-Conditioned LoopCD-Hidden + CUDA_DMA.
 *
 * Build & run (requires curl + jq):
 *   tcc -Wall -Werror -o bench-ple-loopcd scripts/bench-ple-loopcd.c
 *   ./bench-ple-loopcd PhaseG ablation_results.csv
 *
 * Optional env:
 *   LLAMA_URL=http://127.0.0.1:8202
 *   MODEL_ID=qwen4-35b-a3b-exl3-4bpw
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

static void json_escape_f(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else fputc(c, f);
    }
    fputc('"', f);
}

static char *make_haystack_8k(void) {
    size_t cap = 65536;
    char *buf = (char *)malloc(cap);
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, cap - pos,
        "Inspect the telemetry stream below and extract the exact pair <token>:<checksum> "
        "marked by NEEDLE_RECORD. Reply with ONLY <token>:<checksum> and nothing else.\n");
    for (int i = 1; i <= 210; ++i) {
        if (i == 116) {
            pos += (size_t)snprintf(buf + pos, cap - pos,
                "rec %04d: NEEDLE_RECORD token=KNC_PHASE_TOKEN_7741_DELTA checksum=918273 lane=0x1f\n", i);
        } else {
            pos += (size_t)snprintf(buf + pos, cap - pos,
                "rec %04d: stream=hc%d flux=%d drift=0.%04d status=nominal tag=BLK_%04d\n",
                i, i & 3, (i * 37) % 997, (i * 19) % 10000, i * 13);
        }
    }
    return buf;
}

static char *make_haystack_35k(void) {
    size_t cap = 262144;
    char *buf = (char *)malloc(cap);
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, cap - pos,
        "Scan the complete kernel trace below. Find ALPHA_OFFSET and BETA_STRIDE, "
        "compute their integer sum (ALPHA_OFFSET + BETA_STRIDE), and reply with ONLY the integer.\n");
    for (int i = 1; i <= 820; ++i) {
        if (i == 180) {
            pos += (size_t)snprintf(buf + pos, cap - pos,
                "trace %04d: CALIBRATION_MARK ALPHA_OFFSET=317 unit=bytes verified=1\n", i);
        } else if (i == 640) {
            pos += (size_t)snprintf(buf + pos, cap - pos,
                "trace %04d: CALIBRATION_MARK BETA_STRIDE=429 unit=bytes verified=1\n", i);
        } else {
            pos += (size_t)snprintf(buf + pos, cap - pos,
                "trace %04d: bank=%d tile=%03d cycles=%d bw_gbs=11.%02d parity=ok id=SEG_%04d\n",
                i, i & 7, (i * 23) % 512, 1000 + ((i * 71) % 4000), (i * 7) % 100, i * 17);
        }
    }
    return buf;
}

static void trim_ws(char *s) {
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) s[--n] = '\0';
    size_t i = 0;
    while (s[i] && isspace((unsigned char)s[i])) ++i;
    if (i > 0) memmove(s, s + i, n - i + 1);
}

typedef struct {
    const char *name;
    const char *prompt;
    const char *expected;
    int max_tokens;
    int is_json;
} task_t;

static int run_task(const char *url, const char *model_id, const char *phase, const task_t *t, FILE *csv) {
    const char *req_path = "/tmp/ple_bench_req.json";
    FILE *rf = fopen(req_path, "wb");
    if (!rf) return -1;
    fprintf(rf, "{\"model\":");
    json_escape_f(rf, model_id);
    fprintf(rf, ",\"temperature\":0.0,\"seed\":42,\"max_tokens\":%d,\"messages\":[{\"role\":\"user\",\"content\":", t->max_tokens);
    json_escape_f(rf, t->prompt);
    fprintf(rf, "}]}");
    fclose(rf);

    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
        "curl -sf --max-time 300 '%s/v1/chat/completions' "
        "-H 'Content-Type: application/json' -d @%s | "
        "jq -r '["
        "(.timings.prompt_n // 0),"
        "(.timings.prompt_per_second // 0),"
        "(.timings.predicted_n // 0),"
        "(.timings.predicted_per_second // 0),"
        "((.choices[0].message.reasoning_content // \"\") | length),"
        "((.choices[0].message.content // \"\") | gsub(\"[\\r\\n\\t]+\"; \" \"))"
        "] | @tsv'", url, req_path);

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    FILE *pp = popen(cmd, "r");
    if (!pp) return -1;
    char line[8192];
    line[0] = '\0';
    if (!fgets(line, sizeof(line), pp)) {
        pclose(pp);
        fprintf(stderr, "ERR: empty response for %s/%s\n", phase, t->name);
        return -1;
    }
    int rc = pclose(pp);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double wall_s = (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
    if (rc != 0) {
        fprintf(stderr, "ERR: curl/jq rc=%d for %s/%s\n", rc, phase, t->name);
        return -1;
    }

    int prompt_n = 0, pred_n = 0, rsn_len = 0;
    double pp_tps = 0.0, tg_tps = 0.0;
    char content[4096] = {0};
    char *p = line;
    char *toks[6] = {0};
    for (int k = 0; k < 6; ++k) {
        toks[k] = p;
        char *tab = strchr(p, '\t');
        if (tab && k < 5) { *tab = '\0'; p = tab + 1; }
        else break;
    }
    if (toks[0]) prompt_n = atoi(toks[0]);
    if (toks[1]) pp_tps   = atof(toks[1]);
    if (toks[2]) pred_n   = atoi(toks[2]);
    if (toks[3]) tg_tps   = atof(toks[3]);
    if (toks[4]) rsn_len  = atoi(toks[4]);
    if (toks[5]) {
        strncpy(content, toks[5], sizeof(content) - 1);
        trim_ws(content);
    }

    int pass = 0;
    if (t->is_json) {
        FILE *jf = fopen("/tmp/ple_bench_out.txt", "wb");
        if (jf) { fputs(content, jf); fclose(jf); }
        int no_fence = (strstr(content, "```") == NULL);
        int jrc = system("jq -e 'type==\"object\" and .cmd==\"grep\" and .timeout_ms==5000 and (.args|type==\"array\") and ((.args|index(\"-rn\"))!=null) and ((.args|index(\"CUDA_DMA\"))!=null) and ((.args|index(\"ggml/src\"))!=null)' /tmp/ple_bench_out.txt >/dev/null 2>&1");
        pass = (no_fence && jrc == 0) ? 1 : 0;
    } else {
        pass = (strcmp(content, t->expected) == 0) ? 1 : 0;
    }

    printf("[%s] %-12s | %s | p=%5d (pp=%6.1f) | pred=%3d (tg=%5.2f) | rsn=%4d | wall=%5.2fs | out=\"%.48s\"\n",
           phase, t->name, pass ? "PASS" : "FAIL", prompt_n, pp_tps, pred_n, tg_tps, rsn_len, wall_s, content);
    fflush(stdout);
    if (csv) {
        fprintf(csv, "%s,%s,%d,%d,%.2f,%d,%.2f,%d,%.3f,\"%s\"\n",
                phase, t->name, pass, prompt_n, pp_tps, pred_n, tg_tps, rsn_len, wall_s, content);
        fflush(csv);
    }
    return pass;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <phase_label> <csv_path>\n", argv[0]);
        return 2;
    }
    const char *url      = getenv("LLAMA_URL");
    const char *model_id = getenv("MODEL_ID");
    if (!url || !url[0])           url      = "http://127.0.0.1:8202";
    if (!model_id || !model_id[0]) model_id = "qwen4-35b-a3b-exl3-4bpw";

    int math_ans = (47 * 83 - 19 * 61) % 97;
    uint32_t x = 0xA55A1234u;
    uint32_t bit_ans = ((x >> 12) & 0xFFu) ^ (x & 0xFFu);
    if (math_ans != 26 || bit_ans != 149u) {
        fprintf(stderr, "ORACLE_MISMATCH: math=%d bit=%u\n", math_ans, bit_ans);
        return 3;
    }

    char *h8k  = make_haystack_8k();
    char *h35k = make_haystack_35k();

    task_t tasks[] = {
        { "math_mod",
          "Compute (47 * 83 - 19 * 61) mod 97. Reply with only the integer.",
          "26", 512, 0 },
        { "logic_grid",
          "Five servers A, B, C, D, E sit in a row at positions 1, 2, 3, 4, 5. "
          "D is at position 1. B is immediately to the left of C. A is to the right of C. "
          "A is not at position 5. E is not adjacent to D. What position (1..5) is A in? "
          "Reply with only the single digit.",
          "4", 512, 0 },
        { "code_c_bits",
          "In C99: uint32_t x = 0xA55A1234u; uint32_t y = ((x >> 12) & 0xFFu) ^ (x & 0xFFu); "
          "What is y in decimal? Reply with only the integer.",
          "149", 512, 0 },
        { "json_tool",
          "Output ONLY a valid minified JSON object with exact keys \"cmd\",\"args\",\"timeout_ms\" "
          "representing running grep with flags -rn and pattern CUDA_DMA on path ggml/src with timeout 5000. "
          "No markdown fences, no extra text.",
          "JSON", 512, 1 },
        { "niah_8k",  h8k,  "KNC_PHASE_TOKEN_7741_DELTA:918273", 256, 0 },
        { "niah_35k", h35k, "746", 512, 0 }
    };

    FILE *csv = fopen(argv[2], "ab");
    int passed = 0, total = (int)(sizeof(tasks) / sizeof(tasks[0]));
    for (int i = 0; i < total; ++i) {
        int r = run_task(url, model_id, argv[1], &tasks[i], csv);
        if (r > 0) passed++;
    }
    printf("SUMMARY[%s]: %d/%d PASS\n", argv[1], passed, total);
    if (csv) fclose(csv);
    free(h8k);
    free(h35k);
    return 0;
}
