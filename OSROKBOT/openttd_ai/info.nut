class RegentInfo extends AIInfo {
    function GetAuthor()      { return "Regent"; }
    function GetName()        { return "Regent"; }
    function GetShortName()   { return "RGNT"; }
    function GetDescription() { return "Finds a town road and builds one passenger stop."; }
    function GetVersion()     { return 1; }
    function GetDate()        { return "2026-12-01"; }
    function CreateInstance() { return "RegentCompany"; }
    function GetAPIVersion()  { return "15"; }
    function UseAsRandomAI()  { return false; }
}

RegisterAI(RegentInfo());
