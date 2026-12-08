import java.io.*;
import java.nio.charset.StandardCharsets;
import uk.ac.cam.ch.wwmm.opsin.*;

class ParseNames {
    public static void main(String[] args) throws IOException {
        NameToStructure parser = NameToStructure.getInstance();
        BufferedReader input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        PrintWriter output = new PrintWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8));
        for (String name; (name = input.readLine()) != null;) {
            OpsinResult result = parser.parseChemicalName(name);
            output.println(result.getStatus() + "\t" + (result.getSmiles() == null ? "" : result.getSmiles()));
        }
        output.flush();
    }
}
