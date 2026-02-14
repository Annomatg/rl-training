using System;
using CarsProto.Infrastructure.Logging;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Manages curriculum learning for enemy spawn patterns.
/// Gradually shifts from predefined patterns (early training) to random spawns (late training).
/// </summary>
public class ScenarioCurriculum
{
    // Curriculum configuration
    private const float INITIAL_PREDEFINED_CHANCE = 0.8f; // 80% predefined at start
    private const float FINAL_PREDEFINED_CHANCE = 0.2f; // 20% predefined at end
    private const int EPISODES_TO_FULL_RANDOM = 10000; // Episodes to reach full randomness (~1M timesteps)

    // Pattern weights (used when selecting predefined patterns)
    private readonly float[] _patternWeights = new float[]
    {
        0.0f, // Random (not selected in predefined mode)
        0.5f, // WallBlocking (50%)
        0.15f, // Flanking (15%)
        0.10f, // Surrounding (10%)
        0.25f // TargetDefense (25%)
    };

    private readonly Random _random;
    private readonly ILogger _logger;
    private readonly int _envId;
    private float _curriculumProgress = 0.0f; // 0.0 = start, 1.0 = full mastery
    private int _episodeCount = 0;

    // Pattern stability configuration
    private readonly int _episodesPerScenario;
    private EnemySpawnPattern _cachedPattern;
    private int _episodesSinceLastPatternChange = 0;

    public ScenarioCurriculum(int seed, int episodesPerScenario = 5, ILogger logger = null, int envId = -1)
    {
        _random = new Random(seed);
        _episodesPerScenario = Math.Max(1, episodesPerScenario); // Ensure at least 1
        _logger = logger ?? NullLogger.Instance;
        _envId = envId;
    }

    /// <summary>
    /// Update curriculum progress based on episode count.
    /// Call this at the start of each episode.
    /// </summary>
    public void UpdateProgress()
    {
        _episodeCount++;
        _episodesSinceLastPatternChange++;
        // Linear progression from 0 to 1 over EPISODES_TO_FULL_RANDOM episodes
        _curriculumProgress = Math.Min(1.0f, (float)_episodeCount / EPISODES_TO_FULL_RANDOM);
    }

    /// <summary>
    /// Select spawn pattern based on current curriculum progress.
    /// Early: mostly predefined patterns (80%)
    /// Late: mostly random (80%)
    /// Pattern remains stable for _episodesPerScenario episodes before switching.
    /// </summary>
    public EnemySpawnPattern SelectPattern()
    {
        // Check if we need to select a new pattern
        if (_episodesSinceLastPatternChange >= _episodesPerScenario)
        {
            EnemySpawnPattern oldPattern = _cachedPattern;
            _cachedPattern = SelectNewPattern();
            _episodesSinceLastPatternChange = 0;

            // Log pattern change
            string envPrefix = _envId >= 0 ? $"[Env{_envId}] " : "";
            _logger?.Log($"{envPrefix}[PATTERN_CHANGE] Episode {_episodeCount}: {oldPattern} → {_cachedPattern} (cycle complete, {_episodesPerScenario} episodes)");
        }

        return _cachedPattern;
    }

    /// <summary>
    /// Select a new spawn pattern based on current curriculum progress.
    /// This is the original pattern selection logic.
    /// </summary>
    private EnemySpawnPattern SelectNewPattern()
    {
        // Calculate current predefined chance (interpolate between initial and final)
        float predefinedChance = INITIAL_PREDEFINED_CHANCE -
                                 (_curriculumProgress * (INITIAL_PREDEFINED_CHANCE - FINAL_PREDEFINED_CHANCE));

        // Random value [0, 1]
        float roll = (float)_random.NextDouble();

        if (roll < predefinedChance)
        {
            // Select predefined pattern using weighted random
            return SelectWeightedPattern();
        }
        else
        {
            // Use fully random spawning
            return EnemySpawnPattern.Random;
        }
    }

    /// <summary>
    /// Select a predefined pattern using weighted random selection.
    /// </summary>
    private EnemySpawnPattern SelectWeightedPattern()
    {
        // Calculate total weight (excluding Random which is index 0)
        float totalWeight = 0f;
        for (int i = 1; i < _patternWeights.Length; i++)
        {
            totalWeight += _patternWeights[i];
        }

        // Random value [0, totalWeight]
        float roll = (float)_random.NextDouble() * totalWeight;

        // Select pattern based on weight
        float cumulative = 0f;
        for (int i = 1; i < _patternWeights.Length; i++)
        {
            cumulative += _patternWeights[i];
            if (roll < cumulative)
            {
                return (EnemySpawnPattern)i;
            }
        }

        // Fallback (should never happen)
        return EnemySpawnPattern.WallBlocking;
    }

    /// <summary>
    /// Get current curriculum progress [0.0 - 1.0].
    /// </summary>
    public float GetProgress() => _curriculumProgress;

    /// <summary>
    /// Get current episode count.
    /// </summary>
    public int GetEpisodeCount() => _episodeCount;

    /// <summary>
    /// Get current predefined pattern chance [0.0 - 1.0].
    /// </summary>
    public float GetPredefinedChance()
    {
        return INITIAL_PREDEFINED_CHANCE -
               (_curriculumProgress * (INITIAL_PREDEFINED_CHANCE - FINAL_PREDEFINED_CHANCE));
    }

    /// <summary>
    /// Reset curriculum (for new training run).
    /// </summary>
    public void Reset()
    {
        _curriculumProgress = 0.0f;
        _episodeCount = 0;
    }

    /// <summary>
    /// Set episode count (for resuming training with preserved curriculum state).
    /// Automatically recalculates curriculum progress and pattern cache position.
    /// </summary>
    /// <param name="episodeCount">Episode count to restore</param>
    public void SetEpisodeCount(int episodeCount)
    {
        _episodeCount = Math.Max(0, episodeCount);
        _curriculumProgress = Math.Min(1.0f, (float)_episodeCount / EPISODES_TO_FULL_RANDOM);

        // Calculate position in pattern cycle
        _episodesSinceLastPatternChange = episodeCount % _episodesPerScenario;

        // Refresh cached pattern if at cycle boundary
        if (_episodesSinceLastPatternChange == 0)
        {
            _cachedPattern = SelectNewPattern();
        }
    }
}