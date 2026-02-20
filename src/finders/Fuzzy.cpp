#include "Fuzzy.hpp"
#include <algorithm>
#include <thread>
#include <cctype>
#include <cmath>

static bool isWordBoundary(char c) {
    return c == '-' || c == '_' || c == ' ' || c == '.' || c == '/';
}

static bool isCamelCase(char c) {
    return std::isupper(c);
}

static float scoreMatch(const std::string_view query, const std::string_view cand) {
    size_t qLen = query.length();
    size_t cLen = cand.length();

    if (qLen == 0 || cLen == 0)
        return 0.F;

    float  bestScore = 0.F;
    size_t qIdx      = 0;

    for (size_t cIdx = 0; cIdx < cLen && qIdx < qLen; ++cIdx) {
        if (std::tolower(query[qIdx]) == std::tolower(cand[cIdx])) {
            float score = 1.F;

            if (cIdx == 0 || isWordBoundary(cand[cIdx - 1]) || isCamelCase(cand[cIdx])) {
                score += 0.35F;
            }

            if (cIdx > 0 && std::tolower(query[qIdx - 1]) == std::tolower(cand[cIdx - 1])) {
                score += 0.1F;
            }

            bestScore += score;
            ++qIdx;
        }
    }

    if (qIdx != qLen)
        return 0.F;

    float lenPenalty = 1.F / (1.F + 0.1F * (cLen - qLen));

    return bestScore * lenPenalty;
}

struct SScoreData {
    float             score = 0.F;
    SP<IFinderResult> result;
    size_t            idx = 0;
};

static void workerFn(std::vector<SScoreData>& scores, const std::vector<SP<IFinderResult>>& in, const std::string& query, size_t start, size_t end) {
    for (size_t i = start; i < end; ++i) {
        auto& ref = scores[i];

        ref.score = scoreMatch(query, in[i]->fuzzable()) * (1.F + 0.08F * std::log1p(std::max(0.F, static_cast<float>(in[i]->frequency()))));

        ref.result = in[i];
        ref.idx    = i;
    }
}

static std::vector<SP<IFinderResult>> getBestResultsStable(std::vector<SScoreData>& data, size_t n) {
    std::vector<SP<IFinderResult>> resVec;
    resVec.resize(std::min(data.size(), n));

    static auto getBestResult = [](std::vector<SScoreData>& data) -> typename std::vector<SScoreData>::iterator {
        typename std::vector<SScoreData>::iterator result    = data.begin();
        float                                      bestScore = -1.F;
        for (auto it = data.begin(); it != data.end(); ++it) {
            if (it->score > bestScore && it->score >= 0.F) {
                bestScore = it->score;
                result    = it;
            }
        }

        return result;
    };

    for (size_t i = 0; i < std::min(data.size(), n); ++i) {
        auto it   = getBestResult(data);
        it->score = -1.F;
        resVec[i] = it->result;
    }

    return resVec;
}

static constexpr const decltype(sysconf(0)) MAX_THREADS = 10;

std::vector<SP<IFinderResult>>              Fuzzy::getNResults(const std::vector<SP<IFinderResult>>& in, const std::string& query, size_t results) {
    std::vector<SScoreData> scores;
    scores.resize(in.size());

    if (in.size() > 100) {
        auto THREADS = sysconf(_SC_NPROCESSORS_ONLN);
        if (THREADS < 1)
            THREADS = 8;
        THREADS = std::min(THREADS, MAX_THREADS);

        std::vector<std::thread> workerThreads;
        workerThreads.resize(THREADS);
        size_t workElDone = 0, workElPerThread = in.size() / THREADS;
        for (long i = 0; i < THREADS; ++i) {
            if (i == THREADS - 1) {
                workerThreads[i] = std::thread([&, begin = workElDone] { workerFn(scores, in, query, begin, in.size()); });
                break;
            }
            workerThreads[i] = std::thread([&, begin = workElDone, end = workElDone + workElPerThread] { workerFn(scores, in, query, begin, end); });

            workElDone += workElPerThread;
        }

        for (auto& t : workerThreads) {
            if (t.joinable())
                t.join();
        }

        workerThreads.clear();
    } else
        workerFn(scores, in, query, 0, in.size());

    return getBestResultsStable(scores, results);
}
