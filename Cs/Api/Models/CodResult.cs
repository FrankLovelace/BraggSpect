namespace Api.Models;

public class CodResult
{
    public int Id { get; set; }
    public string Formula { get; set; } = "";
    public string Name { get; set; } = "";
    public string SpaceGroup { get; set; } = "";
    public double MatchScore { get; set; }
    public double? TheorPrecision { get; set; }
    public double? ExpRecall { get; set; }
    public int ClusterSize { get; set; } = 1;
    public List<int> VariantIds { get; set; } = new List<int>();
    public int? Year { get; set; }
    public double? A { get; set; }
    public double? B { get; set; }
    public double? C { get; set; }
    public double? Alpha { get; set; }
    public double? Beta { get; set; }
    public double? Gamma { get; set; }
    public List<PeakData> TheoreticalPeaks { get; set; } = new List<PeakData>();
}
