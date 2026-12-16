#define TINY_COUNT 3
#define TINY_MASK (1 << 4)

typedef int tiny_token;

typedef struct tiny_params {
    int n;
    float scale;
    bool flag;
} tiny_params;

enum tiny_mode {
    TINY_MODE_A,
    TINY_MODE_B = 5,
    TINY_MODE_C,
    TINY_MODE_MASK = TINY_MASK,
};

struct tiny_ctx;

void tiny_init(void);
const char * tiny_version(void);
struct tiny_ctx * tiny_open(struct tiny_params p, enum tiny_mode m);
int32_t tiny_decode(struct tiny_ctx * ctx, tiny_token * tokens, int32_t n);
int32_t tiny_count(void);
