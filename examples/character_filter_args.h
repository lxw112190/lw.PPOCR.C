#ifndef LW_EXAMPLE_CHARACTER_FILTER_ARGS_H
#define LW_EXAMPLE_CHARACTER_FILTER_ARGS_H

#include <string.h>

/* Consume trailing option/value pairs, leaving the positional CLI unchanged. */
static int lw_example_parse_character_filter(int* count, char** values, int minimum,
                                             const char** allowed, const char** blocked) {
    while (*count >= minimum + 2) {
        const char* option = values[*count - 2];
        const char** output;
        if (strcmp(option, "--allow-chars") == 0)
            output = allowed;
        else if (strcmp(option, "--block-chars") == 0)
            output = blocked;
        else
            break;
        if (*output != NULL) return 0;
        *output = values[*count - 1];
        *count -= 2;
    }
    return 1;
}

#endif
