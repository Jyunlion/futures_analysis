package taifex

import "testing"

func TestParsePutCallRatio(t *testing.T) {
	rows, err := ParsePutCallRatio([]byte("date,p,c,r,po,co,ro\n2015/01/30,278957,262655,106.21,537451,481923,111.52,\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1 || rows[0]["date"] != "2015-01-30" || rows[0]["put_open_interest"] != 537451.0 || rows[0]["call_open_interest"] != 481923.0 {
		t.Fatalf("unexpected rows %v", rows)
	}
}

func TestParseRejectsWebPageAndBrokenRows(t *testing.T) {
	for _, body := range []string{"", "<!DOCTYPE HTML><html></html>", "a,b,c,d,e,f,g\n2015/01/30,x,1,1,1,1,1,\n", "a,b,c,d,e,f,g\n2015/01/30,1\n"} {
		if _, err := ParsePutCallRatio([]byte(body)); err == nil {
			t.Errorf("expected an error for %q", body)
		}
	}
}

func TestParseFinalSettlement(t *testing.T) {
	page := `<TR class="12bk"><TD width="14%">2020/03/18</TD> <TD>202003  </TD> <TD align=right>9,218.67</TD></TR>
<TR><TD>2020/03/11</TD><TD>202003W2</TD><TD>10895</TD></TR>`
	rows, err := ParseFinalSettlement([]byte(page))
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 || rows[0]["date"] != "2020-03-18" || rows[0]["price"] != 9218.67 || rows[1]["expiry"] != "202003W2" {
		t.Fatalf("unexpected rows %v", rows)
	}
	if _, err := ParseFinalSettlement([]byte("<html></html>")); err == nil {
		t.Fatal("expected an error for a page without prices")
	}
}
