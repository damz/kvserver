// test_main.cpp - runs every registered test; an argument filters by substring of the name.
#include <cstring>
#include <iostream>

#include "test_framework.h"

int main(int argc, char ** argv) {
    const char * filter = argc > 1 ? argv[1] : "";
    int ran = 0;
    for (const kvtest::Test & test : kvtest::tests()) {
        if (filter[0] && !std::strstr(test.name, filter)) {
            continue;
        }
        ++ran;
        kvtest::current() = test.name;
        const int before = kvtest::checks();
        const char * verdict = "ok  ";
        try {
            test.run();
        } catch (const kvtest::CheckFailure &) {
            verdict = "FAIL";
            ++kvtest::failed_tests();
        } catch (const std::exception & e) {
            std::cout << "    ERROR " << test.name << ": " << e.what() << "\n";
            verdict = "ERROR";
            ++kvtest::failed_tests();
        }
        std::cout << verdict << " " << test.name << " (" << (kvtest::checks() - before) << " checks)" << std::endl;   // flushed: a crash must not swallow the output
    }
    std::cout << (ran - kvtest::failed_tests()) << " of " << ran << " tests passed, " << kvtest::checks() << " checks" << std::endl;
    return kvtest::failed_tests() == 0 && ran > 0 ? 0 : 1;
}
