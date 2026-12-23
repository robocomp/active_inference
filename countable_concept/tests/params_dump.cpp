// params_dump <repo> <outdir> — writes <outdir>/<class>.params.txt for every box card (the Task 6 fixture; built at the PRE-change commit).
#include <clocale>
#include <fstream>
#include <locale>
#include <cstdio>
#include "params_text.h"
int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    if (argc < 3) return 2;
    const std::string repo = argv[1], out = argv[2];
    for (const auto& [cls, rel] : ptext::kBoxCards)
    {
        const auto cfg = ptext::load_cfg(repo, cls, rel);
        std::ofstream f(std::filesystem::path(out) / (std::string(cls) + ".params.txt"));
        f.imbue(std::locale::classic());
        f << ptext::params_text(ptext::card_params(cfg));
        std::printf("%s ok\n", cls);
    }
}
